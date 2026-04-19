"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


def compute_alibi_bias(n_head: int, seq_length: int, device: torch.device) -> torch.Tensor:
    """
    Compute ALiBi (Attention with Linear Biases) bias tensor.
    ALiBi adds a linear bias to attention scores based on token distance.
    
    Args:
        n_head: Number of attention heads
        seq_length: Maximum sequence length
        device: Device to create the tensor on
        
    Returns:
        ALiBi bias tensor of shape (1, n_head, seq_length, seq_length)
    """
    # Compute slopes for each head: 2^(-8/n_head * (i+1)) for i in 0..n_head-1
    # This is the ALiBi paper's recommended slope configuration
    slopes = torch.tensor(
        [2 ** (-8 / n_head * (i + 1)) for i in range(n_head)],
        dtype=torch.float32,
        device=device
    )
    
    # Create position difference matrix: [seq_length, seq_length]
    # alibi_bias[i, j] = -(i - j) for causal attention (only look back)
    position_ids = torch.arange(seq_length, device=device)
    relative_position = position_ids[None, :] - position_ids[:, None]
    
    # Apply causal mask: future positions get -inf bias
    causal_mask = relative_position > 0
    relative_position = relative_position.masked_fill(causal_mask, 0)
    
    # Apply slopes to each head: [n_head, seq_length, seq_length]
    alibi_bias = slopes[:, None, None] * relative_position
    
    # Mask future positions with -inf
    alibi_bias = alibi_bias.masked_fill(causal_mask[None, :, :], float('-inf'))
    
    # Add batch dimension: [1, n_head, seq_length, seq_length]
    return alibi_bias[None, :, :, :]


def compute_rope_frequencies(
    head_dim: int,
    seq_length: int,
    device: torch.device,
    base: float = 10000.0
) -> torch.Tensor:
    """
    Compute RoPE (Rotary Position Embedding) frequencies.
    
    Args:
        head_dim: Dimension of each attention head
        seq_length: Maximum sequence length
        device: Device to create the tensor on
        base: Base for the frequency computation
        
    Returns:
        Frequencies tensor of shape (seq_length, head_dim // 2)
    """
    # Compute the inverse frequencies: theta_i = base^(-2i/head_dim)
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    
    # Create position indices
    position_ids = torch.arange(seq_length, device=device)
    
    # Compute outer product: [seq_length, head_dim // 2]
    freqs = torch.einsum("i,j->ij", position_ids, inv_freq)
    
    return freqs


def apply_rope(
    x: torch.Tensor,
    freqs: torch.Tensor,
    position_offset: int = 0
) -> torch.Tensor:
    """
    Apply Rotary Position Embedding to the input tensor.
    
    Args:
        x: Input tensor of shape (batch_size, n_head, seq_length, head_dim)
        freqs: Frequency tensor of shape (max_seq_length, head_dim // 2)
        position_offset: Offset for position indices (used in KV cache scenarios)
        
    Returns:
        Tensor with RoPE applied, same shape as input
    """
    batch_size, n_head, seq_length, head_dim = x.shape
    
    # Get the relevant frequencies based on position
    if position_offset + seq_length > freqs.shape[0]:
        # Need to extend frequencies
        freqs = torch.cat([
            freqs,
            compute_rope_frequencies(
                head_dim, 
                position_offset + seq_length - freqs.shape[0], 
                x.device,
                base=10000.0
            )
        ], dim=0)
    
    # Select frequencies for current positions
    freqs = freqs[position_offset:position_offset + seq_length]  # [seq_length, head_dim // 2]
    
    # Reshape x for RoPE: separate even and odd dimensions
    x_reshaped = x.reshape(batch_size, n_head, seq_length, head_dim // 2, 2)
    x1, x2 = x_reshaped[..., 0], x_reshaped[..., 1]  # Each: [batch_size, n_head, seq_length, head_dim // 2]
    
    # Compute cos and sin
    cos = freqs.cos()[None, None, :, :]  # [1, 1, seq_length, head_dim // 2]
    sin = freqs.sin()[None, None, :, :]  # [1, 1, seq_length, head_dim // 2]
    
    # Apply rotation: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    x1_rot = x1 * cos - x2 * sin
    x2_rot = x1 * sin + x2 * cos
    
    # Reshape back
    x_rot = torch.stack([x1_rot, x2_rot], dim=-1)
    x_rot = x_rot.reshape(batch_size, n_head, seq_length, head_dim)
    
    return x_rot

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):
    """
    Causal Self-Attention layer with support for:
    - KV Cache for efficient inference
    - Multi-Query Attention (MQA) / Grouped Query Attention (GQA)
    - RoPE (Rotary Position Embedding)
    - ALiBi (Attention with Linear Biases)
    """

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        
        # Determine KV head count (for MQA/GQA)
        self.n_kv_head = config.n_kv_head if config.n_kv_head is not None else config.n_head
        assert self.n_kv_head <= config.n_head
        assert config.n_head % self.n_kv_head == 0, "n_head must be divisible by n_kv_head"
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.positional_encoding = config.positional_encoding
        self.layer_idx = layer_idx
        
        # Number of times to repeat KV heads to match Q heads
        self.n_rep = config.n_head // self.n_kv_head
        
        # Projection layers
        # For standard MHA: n_kv_head = n_head, so q_proj + k_proj + v_proj = 3 * n_embd
        # For MQA: n_kv_head = 1, so k_proj and v_proj are smaller
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias)
        
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        # Regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        # Flash attention support
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        
        # For non-flash attention, we need causal mask
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            self.register_buffer(
                "bias", 
                torch.tril(torch.ones(config.block_size, config.block_size))
                .view(1, 1, config.block_size, config.block_size)
            )
        
        # RoPE frequencies buffer (will be populated on first forward if needed)
        self.register_buffer("rope_freqs", None, persistent=False)
        
        # ALiBi bias buffer (will be populated on first forward if needed)
        self.register_buffer("alibi_bias", None, persistent=False)

    def _get_rope_freqs(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """Get or compute RoPE frequencies."""
        if self.rope_freqs is None or self.rope_freqs.shape[0] < seq_length:
            self.rope_freqs = compute_rope_frequencies(
                self.head_dim, seq_length, device
            )
        return self.rope_freqs

    def _get_alibi_bias(self, seq_length: int, device: torch.device) -> torch.Tensor:
        """Get or compute ALiBi bias."""
        if self.alibi_bias is None or self.alibi_bias.shape[-1] < seq_length:
            # For MQA/GQA, we need to create bias for n_kv_head and then repeat
            bias = compute_alibi_bias(self.n_kv_head, seq_length, device)
            # If using MQA/GQA, we'll repeat when applying
            self.alibi_bias = bias
        return self.alibi_bias

    def _repeat_kv(self, x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """
        Repeat KV heads to match Q heads for MQA/GQA.
        Input shape: (B, n_kv_head, T, head_dim)
        Output shape: (B, n_head, T, head_dim)
        """
        if n_rep == 1:
            return x
        
        B, n_kv_head, T, head_dim = x.shape
        x = x[:, :, None, :, :].expand(B, n_kv_head, n_rep, T, head_dim)
        return x.reshape(B, n_kv_head * n_rep, T, head_dim)

    def forward(
        self, 
        x: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_length, n_embd)
            past_key_value: Optional tuple of (past_key, past_value) from previous forward pass
            use_cache: Whether to return the new key_value for caching
            position_offset: Offset for position indices (used in KV cache scenarios)
            
        Returns:
            output: Output tensor of shape (batch_size, seq_length, n_embd)
            past_key_value: Optional tuple of (key, value) if use_cache is True
        """
        B, T, C = x.size()
        
        # Calculate Q, K, V projections
        q = self.q_proj(x)  # (B, T, n_head * head_dim)
        k = self.k_proj(x)  # (B, T, n_kv_head * head_dim)
        v = self.v_proj(x)  # (B, T, n_kv_head * head_dim)
        
        # Reshape and transpose for attention
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv_head, T, head_dim)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv_head, T, head_dim)
        
        # Apply RoPE if configured
        if self.positional_encoding == 'rope':
            freqs = self._get_rope_freqs(position_offset + T, x.device)
            q = apply_rope(q, freqs, position_offset)
            # For K, if using KV cache, we need to consider past positions
            if past_key_value is not None:
                # When KV cache is used, current k is only the new token(s)
                # past_k already has RoPE applied from previous steps
                k = apply_rope(k, freqs, position_offset)
            else:
                k = apply_rope(k, freqs, position_offset)
        
        # Handle KV Cache
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)  # (B, n_kv_head, past_T + T, head_dim)
            v = torch.cat([past_v, v], dim=2)  # (B, n_kv_head, past_T + T, head_dim)
        
        # Prepare cache output
        new_key_value = (k, v) if use_cache else None
        
        # For MQA/GQA: repeat KV heads to match Q heads
        k = self._repeat_kv(k, self.n_rep)  # (B, n_head, kv_seq_length, head_dim)
        v = self._repeat_kv(v, self.n_rep)  # (B, n_head, kv_seq_length, head_dim)
        
        # Get the full KV sequence length
        kv_seq_length = k.size(2)
        
        # Causal self-attention
        if self.flash:
            # Flash attention with causal mask
            # Note: For ALiBi, flash attention doesn't support custom attn_mask with is_causal
            if self.positional_encoding == 'alibi':
                # Fall back to manual attention for ALiBi
                attn_mask = None
                is_causal = False
                
                # Compute attention scores manually
                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                
                # Add ALiBi bias
                alibi_bias = self._get_alibi_bias(kv_seq_length, x.device)
                # Slice to current sequence length and repeat for MQA if needed
                alibi_bias = alibi_bias[:, :, :T, :kv_seq_length]
                if self.n_rep > 1:
                    # Repeat ALiBi bias for each Q head group
                    alibi_bias = alibi_bias.repeat(1, self.n_rep, 1, 1)
                
                # Add causal mask
                if T > 1 or past_key_value is None:
                    # Only need causal mask for first token or when not using cache
                    causal_mask = torch.ones(T, kv_seq_length, device=x.device)
                    causal_mask = torch.tril(causal_mask, diagonal=position_offset)
                    causal_mask = causal_mask.view(1, 1, T, kv_seq_length)
                    att = att.masked_fill(causal_mask == 0, float('-inf'))
                
                # Add ALiBi bias (only to non-masked positions)
                att = att + alibi_bias
                
                att = F.softmax(att, dim=-1)
                att = self.attn_dropout(att)
                y = att @ v  # (B, n_head, T, head_dim)
            else:
                # Standard flash attention with causal mask
                # When using KV cache, only the current token needs to attend,
                # and we can use is_causal=False since the KV cache already includes history
                if past_key_value is not None:
                    # Incremental decoding: current token attends to all past tokens
                    is_causal = False
                else:
                    is_causal = True
                
                y = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, 
                    attn_mask=None, 
                    dropout_p=self.dropout if self.training else 0, 
                    is_causal=is_causal
                )
        else:
            # Manual attention implementation
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            
            # Add ALiBi bias if configured
            if self.positional_encoding == 'alibi':
                alibi_bias = self._get_alibi_bias(kv_seq_length, x.device)
                alibi_bias = alibi_bias[:, :, :T, :kv_seq_length]
                if self.n_rep > 1:
                    alibi_bias = alibi_bias.repeat(1, self.n_rep, 1, 1)
                att = att + alibi_bias
            
            # Apply causal mask
            if past_key_value is None or T > 1:
                # Create causal mask: current position can attend to current and past positions
                causal_mask = self.bias[:, :, position_offset:position_offset+T, :kv_seq_length]
                att = att.masked_fill(causal_mask == 0, float('-inf'))
            
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, n_head, T, head_dim)
        
        # Re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        
        return y, new_key_value

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config, layer_idx=layer_idx)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self, 
        x: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_key_value = self.attn(
            self.ln_1(x), 
            past_key_value=past_key_value,
            use_cache=use_cache,
            position_offset=position_offset,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, new_key_value

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = None  # None means same as n_head (standard MHA), set to 1 for MQA, or other values for GQA
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    positional_encoding: str = 'learned'  # 'learned', 'rope', 'alibi'
    tie_embeddings: bool = True  # whether to tie embedding and lm_head weights

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # Validate positional encoding option
        assert config.positional_encoding in ['learned', 'rope', 'alibi'], \
            f"positional_encoding must be 'learned', 'rope', or 'alibi', got {config.positional_encoding}"

        # Build transformer components
        transformer_dict = dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config, layer_idx=i) for i in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        )
        
        # Only add learned position embeddings if using 'learned' positional encoding
        if config.positional_encoding == 'learned':
            transformer_dict['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        
        self.transformer = nn.ModuleDict(transformer_dict)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Weight tying (optional)
        if config.tie_embeddings:
            # with weight tying when using torch.compile() some warnings get generated:
            # "UserWarning: functional_call was passed multiple values for tied weights.
            # This behavior is deprecated and will be an error in future versions"
            # not 100% sure what this is, so far seems to be harmless. TODO investigate
            self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and self.config.positional_encoding == 'learned':
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, 
        idx: torch.Tensor, 
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]]]:
        """
        Args:
            idx: Input token indices of shape (batch_size, seq_length)
            targets: Optional target token indices for loss computation
            past_key_values: Optional tuple of past (key, value) tuples from each layer for KV caching
            use_cache: Whether to return the new key_values for caching
            
        Returns:
            logits: Output logits
            loss: Optional loss if targets are provided
            past_key_values: Optional tuple of (key, value) tuples if use_cache is True
        """
        device = idx.device
        b, t = idx.size()
        
        # Calculate position offset for KV cache
        if past_key_values is not None:
            # past_key_values[0] is (k, v) from first layer
            # k has shape (B, n_kv_head, past_T, head_dim)
            past_T = past_key_values[0][0].size(2)
            position_offset = past_T
            total_seq_length = past_T + t
        else:
            position_offset = 0
            total_seq_length = t
        
        assert total_seq_length <= self.config.block_size, \
            f"Cannot forward sequence of total length {total_seq_length}, block size is only {self.config.block_size}"

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        
        # Handle position encoding based on config
        if self.config.positional_encoding == 'learned':
            pos = torch.arange(position_offset, position_offset + t, dtype=torch.long, device=device)
            pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
            x = self.transformer.drop(tok_emb + pos_emb)
        else:
            # For 'rope' and 'alibi', position info is handled inside attention
            x = self.transformer.drop(tok_emb)
        
        # Iterate through blocks, handling KV cache
        presents = () if use_cache else None
        for i, block in enumerate(self.transformer.h):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, present = block(
                x, 
                past_key_value=past_kv,
                use_cache=use_cache,
                position_offset=position_offset,
            )
            if use_cache:
                presents = presents + (present,)
        
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss, presents

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        
        # Only crop wpe if using learned positional encoding
        if self.config.positional_encoding == 'learned':
            self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        """
        Load pretrained GPT-2 weights from HuggingFace.
        
        Note: For backward compatibility with original GPT-2, this method forces:
        - positional_encoding='learned' (GPT-2 uses learned position embeddings)
        - n_kv_head=None (standard MHA, not MQA/GQA)
        - tie_embeddings=True (GPT-2 ties embeddings)
        
        If you want to use RoPE, ALiBi, or MQA with pretrained weights, you'll need
        to either train from scratch or implement a weight conversion strategy.
        """
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        config_args['positional_encoding'] = 'learned'  # GPT-2 uses learned pos embeddings
        config_args['n_kv_head'] = None  # Standard MHA for GPT-2 compatibility
        config_args['tie_embeddings'] = True  # GPT-2 uses weight tying
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        
        # The HF model uses 'attn.c_attn' which combines q, k, v projections
        # Our model uses separate 'attn.q_proj', 'attn.k_proj', 'attn.v_proj'
        # We need to map these correctly
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        
        # Build a mapping from HF keys to our keys
        hf_to_our_key_mapping = {}
        for k in sd_keys_hf:
            if 'attn.c_attn' in k:
                # HF's c_attn is q_proj | k_proj | v_proj concatenated
                # We'll handle these separately
                continue
            else:
                hf_to_our_key_mapping[k] = k
        
        # First, copy all non-attention weights
        for hf_key, our_key in hf_to_our_key_mapping.items():
            if any(hf_key.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[hf_key].shape[::-1] == sd[our_key].shape
                with torch.no_grad():
                    sd[our_key].copy_(sd_hf[hf_key].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[hf_key].shape == sd[our_key].shape
                with torch.no_grad():
                    sd[our_key].copy_(sd_hf[hf_key])
        
        # Now handle the attention weights (q_proj, k_proj, v_proj from c_attn)
        for layer_idx in range(config.n_layer):
            hf_attn_key = f'transformer.h.{layer_idx}.attn.c_attn'
            our_q_key = f'transformer.h.{layer_idx}.attn.q_proj'
            our_k_key = f'transformer.h.{layer_idx}.attn.k_proj'
            our_v_key = f'transformer.h.{layer_idx}.attn.v_proj'
            
            # HF's c_attn.weight shape: (3 * n_embd, n_embd) - but it's Conv1D so transposed
            # HF's c_attn.bias shape: (3 * n_embd,)
            hf_weight = sd_hf[f'{hf_attn_key}.weight']  # (3 * n_embd, n_embd)
            hf_bias = sd_hf[f'{hf_attn_key}.bias']  # (3 * n_embd,)
            
            # Split into q, k, v. In HF, the order is q | k | v along the first dimension
            n_embd = config.n_embd
            q_weight = hf_weight[:n_embd, :]  # (n_embd, n_embd)
            k_weight = hf_weight[n_embd:2*n_embd, :]  # (n_embd, n_embd)
            v_weight = hf_weight[2*n_embd:, :]  # (n_embd, n_embd)
            
            q_bias = hf_bias[:n_embd]  # (n_embd,)
            k_bias = hf_bias[n_embd:2*n_embd]  # (n_embd,)
            v_bias = hf_bias[2*n_embd:]  # (n_embd,)
            
            # HF uses Conv1D, so we need to transpose the weights
            with torch.no_grad():
                sd[f'{our_q_key}.weight'].copy_(q_weight.t())
                sd[f'{our_k_key}.weight'].copy_(k_weight.t())
                sd[f'{our_v_key}.weight'].copy_(v_weight.t())
                
                if config.bias:
                    sd[f'{our_q_key}.bias'].copy_(q_bias)
                    sd[f'{our_k_key}.bias'].copy_(k_bias)
                    sd[f'{our_v_key}.bias'].copy_(v_bias)

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(
        self, 
        idx: torch.Tensor, 
        max_new_tokens: int, 
        temperature: float = 1.0, 
        top_k: Optional[int] = None,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        
        Args:
            idx: Input token indices of shape (batch_size, seq_length)
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature (1.0 = no change, < 1.0 = less random)
            top_k: If provided, only sample from top_k most likely tokens
            use_kv_cache: Whether to use KV caching for faster generation
        """
        if use_kv_cache:
            return self._generate_with_cache(idx, max_new_tokens, temperature, top_k)
        else:
            return self._generate_without_cache(idx, max_new_tokens, temperature, top_k)
    
    def _generate_without_cache(
        self, 
        idx: torch.Tensor, 
        max_new_tokens: int, 
        temperature: float = 1.0, 
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Original generation method without KV cache."""
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
    
    def _generate_with_cache(
        self, 
        idx: torch.Tensor, 
        max_new_tokens: int, 
        temperature: float = 1.0, 
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Generation method with KV caching for faster inference."""
        batch_size, seq_length = idx.size()
        
        # Step 1: Process the initial prompt to fill the KV cache
        if seq_length > 0:
            # Crop if necessary
            idx_cond = idx if seq_length <= self.config.block_size else idx[:, -self.config.block_size:]
            # First forward pass to get initial KV cache
            logits, _, past_key_values = self(idx_cond, use_cache=True)
            
            # Get the next token prediction from the last position
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        else:
            past_key_values = None
            idx_next = idx
        
        # Step 2: Generate remaining tokens using KV cache
        for i in range(max_new_tokens - 1 if seq_length > 0 else max_new_tokens):
            # Check if we've exceeded block size
            current_total_length = idx.size(1)
            if current_total_length > self.config.block_size:
                # Need to evict the oldest entries from KV cache
                # For simplicity, we'll fall back to non-cache mode for this step
                # In production, you'd implement proper KV cache eviction
                idx_cond = idx[:, -self.config.block_size:]
                logits, _, past_key_values = self(idx_cond, use_cache=True)
            else:
                # Only pass the last token
                idx_next = idx[:, [-1]]
                logits, _, past_key_values = self(
                    idx_next, 
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            
            # Get prediction
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
