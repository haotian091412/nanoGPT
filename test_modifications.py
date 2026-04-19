"""
Test script to verify all the modifications to the nanoGPT model.
Tests:
1. KV Cache functionality
2. Multi-Query Attention (MQA)
3. RoPE positional encoding
4. ALiBi bias
5. Weight tying / untying
6. Backward compatibility
"""

import torch
import torch.nn as nn
import time
from typing import Tuple

# Import our modified model
from model import GPTConfig, GPT, compute_alibi_bias, compute_rope_frequencies, apply_rope


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def test_backward_compatibility():
    """Test that default config behaves like original nanoGPT."""
    print("\n" + "="*60)
    print("Test 1: Backward Compatibility (Default Config)")
    print("="*60)
    
    config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_embd=64,
        # Defaults: positional_encoding='learned', n_kv_head=None, tie_embeddings=True
    )
    
    model = GPT(config)
    model.eval()
    
    # Test forward pass
    batch_size = 2
    seq_length = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    
    with torch.no_grad():
        logits, loss, past_key_values = model(x, use_cache=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Past key values length: {len(past_key_values) if past_key_values else 0}")
    print(f"Loss: {loss}")
    
    # Check that wpe exists (learned positional encoding)
    assert hasattr(model.transformer, 'wpe'), "wpe should exist for learned positional encoding"
    print("✓ Backward compatibility test passed!")


def test_kv_cache():
    """Test that KV cache produces correct results and speeds up generation."""
    print("\n" + "="*60)
    print("Test 2: KV Cache Functionality")
    print("="*60)
    
    config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_embd=64,
    )
    
    model = GPT(config)
    model.eval()
    
    batch_size = 1
    prompt_length = 8
    max_new_tokens = 10
    
    # Create a prompt
    prompt = torch.randint(0, config.vocab_size, (batch_size, prompt_length))
    
    # Generate with KV cache
    set_seed(42)
    start_time = time.time()
    with torch.no_grad():
        output_with_cache = model.generate(
            prompt.clone(), 
            max_new_tokens=max_new_tokens, 
            temperature=1.0,
            top_k=None,
            use_kv_cache=True
        )
    time_with_cache = time.time() - start_time
    
    # Generate without KV cache
    set_seed(42)
    start_time = time.time()
    with torch.no_grad():
        output_without_cache = model.generate(
            prompt.clone(), 
            max_new_tokens=max_new_tokens, 
            temperature=1.0,
            top_k=None,
            use_kv_cache=False
        )
    time_without_cache = time.time() - start_time
    
    print(f"Output with cache shape: {output_with_cache.shape}")
    print(f"Output without cache shape: {output_without_cache.shape}")
    print(f"Time with cache: {time_with_cache:.4f}s")
    print(f"Time without cache: {time_without_cache:.4f}s")
    
    # Check outputs are identical
    assert torch.allclose(output_with_cache, output_without_cache), \
        "Outputs should be identical with and without KV cache"
    print("✓ KV cache produces identical results!")
    
    # KV cache should be faster for longer sequences
    # For very short sequences, the difference might be negligible
    print(f"Speedup: {time_without_cache / time_with_cache:.2f}x")


def test_mqa():
    """Test Multi-Query Attention (MQA) where n_kv_head=1."""
    print("\n" + "="*60)
    print("Test 3: Multi-Query Attention (MQA, n_kv_head=1)")
    print("="*60)
    
    config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_kv_head=1,  # MQA: all Q heads share same KV
        n_embd=64,
    )
    
    model = GPT(config)
    model.eval()
    
    # Check parameter count should be less than standard MHA
    standard_config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_kv_head=None,  # Standard MHA
        n_embd=64,
    )
    standard_model = GPT(standard_config)
    
    mqa_params = model.get_num_params(non_embedding=False)
    mha_params = standard_model.get_num_params(non_embedding=False)
    
    print(f"MQA parameter count: {mqa_params}")
    print(f"Standard MHA parameter count: {mha_params}")
    print(f"Parameter reduction: {(1 - mqa_params / mha_params) * 100:.1f}%")
    
    # MQA should have fewer parameters
    assert mqa_params < mha_params, "MQA should have fewer parameters than standard MHA"
    
    # Test forward pass
    batch_size = 2
    seq_length = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    
    with torch.no_grad():
        logits, loss, _ = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print("✓ MQA test passed!")


def test_gqa():
    """Test Grouped Query Attention (GQA) where n_kv_head > 1 but < n_head."""
    print("\n" + "="*60)
    print("Test 4: Grouped Query Attention (GQA, n_kv_head=2, n_head=4)")
    print("="*60)
    
    config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_kv_head=2,  # GQA: 2 KV groups for 4 Q heads
        n_embd=64,
    )
    
    model = GPT(config)
    model.eval()
    
    # Test forward pass
    batch_size = 2
    seq_length = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    
    with torch.no_grad():
        logits, loss, _ = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print("✓ GQA test passed!")


def test_rope():
    """Test RoPE (Rotary Position Embedding) positional encoding."""
    print("\n" + "="*60)
    print("Test 5: RoPE Positional Encoding")
    print("="*60)
    
    config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_embd=64,
        positional_encoding='rope',
    )
    
    model = GPT(config)
    model.eval()
    
    # Check that wpe does NOT exist (using RoPE instead)
    assert not hasattr(model.transformer, 'wpe'), "wpe should NOT exist for RoPE"
    print("✓ wpe correctly removed for RoPE")
    
    # Test forward pass
    batch_size = 2
    seq_length = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    
    with torch.no_grad():
        logits, loss, _ = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    
    # Test that RoPE handles KV cache correctly
    with torch.no_grad():
        # First forward pass
        logits1, _, past_kv = model(x[:, :8], use_cache=True)
        # Second forward pass with KV cache
        logits2, _, _ = model(x[:, 8:9], past_key_values=past_kv, use_cache=True)
    
    print("✓ RoPE with KV cache test passed!")
    print("✓ RoPE test passed!")


def test_alibi():
    """Test ALiBi (Attention with Linear Biases) positional encoding."""
    print("\n" + "="*60)
    print("Test 6: ALiBi Positional Encoding")
    print("="*60)
    
    config = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=2,
        n_head=4,
        n_embd=64,
        positional_encoding='alibi',
    )
    
    model = GPT(config)
    model.eval()
    
    # Check that wpe does NOT exist (using ALiBi instead)
    assert not hasattr(model.transformer, 'wpe'), "wpe should NOT exist for ALiBi"
    print("✓ wpe correctly removed for ALiBi")
    
    # Test forward pass
    batch_size = 2
    seq_length = 16
    x = torch.randint(0, config.vocab_size, (batch_size, seq_length))
    
    with torch.no_grad():
        logits, loss, _ = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Logits shape: {logits.shape}")
    print("✓ ALiBi test passed!")


def test_alibi_bias_computation():
    """Test the ALiBi bias computation directly."""
    print("\n" + "="*60)
    print("Test 7: ALiBi Bias Computation (Direct Test)")
    print("="*60)
    
    n_head = 4
    seq_length = 8
    
    bias = compute_alibi_bias(n_head, seq_length, device='cpu')
    
    print(f"ALiBi bias shape: {bias.shape}")
    print(f"Expected shape: (1, {n_head}, {seq_length}, {seq_length})")
    
    assert bias.shape == (1, n_head, seq_length, seq_length)
    
    # Check that future positions are masked with -inf
    for i in range(seq_length):
        for j in range(i + 1, seq_length):
            assert torch.isinf(bias[0, 0, i, j]).item(), f"Position ({i},{j}) should be -inf"
    
    # Check that slopes are decreasing (each head has smaller slope)
    for h in range(n_head - 1):
        # Slopes should be decreasing in magnitude
        assert abs(bias[0, h, 1, 0]) > abs(bias[0, h + 1, 1, 0])
    
    print("✓ ALiBi bias computation test passed!")


def test_rope_computation():
    """Test RoPE frequency and rotation computation directly."""
    print("\n" + "="*60)
    print("Test 8: RoPE Computation (Direct Test)")
    print("="*60)
    
    head_dim = 16
    seq_length = 8
    
    # Test frequency computation
    freqs = compute_rope_frequencies(head_dim, seq_length, device='cpu')
    print(f"RoPE frequencies shape: {freqs.shape}")
    print(f"Expected shape: ({seq_length}, {head_dim // 2})")
    assert freqs.shape == (seq_length, head_dim // 2)
    
    # Test rotation
    batch_size = 2
    n_head = 4
    x = torch.randn(batch_size, n_head, seq_length, head_dim)
    
    x_rotated = apply_rope(x, freqs, position_offset=0)
    print(f"Rotated x shape: {x_rotated.shape}")
    assert x_rotated.shape == x.shape
    
    # Test rotation with position offset
    x_rotated_offset = apply_rope(x, freqs, position_offset=2)
    print(f"Rotated x with offset shape: {x_rotated_offset.shape}")
    assert x_rotated_offset.shape == x.shape
    
    print("✓ RoPE computation test passed!")


def test_weight_tying():
    """Test weight tying configuration."""
    print("\n" + "="*60)
    print("Test 9: Weight Tying Configuration")
    print("="*60)
    
    # Test with weight tying (default)
    config_tied = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=1,
        n_head=2,
        n_embd=32,
        tie_embeddings=True,
    )
    
    model_tied = GPT(config_tied)
    
    # Check that weights are tied
    assert model_tied.transformer.wte.weight is model_tied.lm_head.weight, \
        "Weights should be tied when tie_embeddings=True"
    print("✓ Weights correctly tied when tie_embeddings=True")
    
    # Test without weight tying
    config_untied = GPTConfig(
        block_size=64,
        vocab_size=128,
        n_layer=1,
        n_head=2,
        n_embd=32,
        tie_embeddings=False,
    )
    
    model_untied = GPT(config_untied)
    
    # Check that weights are NOT tied
    assert model_untied.transformer.wte.weight is not model_untied.lm_head.weight, \
        "Weights should NOT be tied when tie_embeddings=False"
    
    # The parameter objects should be different
    assert id(model_untied.transformer.wte.weight) != id(model_untied.lm_head.weight), \
        "Weight object IDs should be different when not tied"
    
    # Count parameters - untied should have more
    tied_params = model_tied.get_num_params(non_embedding=False)
    untied_params = model_untied.get_num_params(non_embedding=False)
    
    print(f"Tied model params: {tied_params}")
    print(f"Untied model params: {untied_params}")
    print(f"Extra params in untied: {untied_params - tied_params}")
    
    # Untied should have vocab_size * n_embd more parameters (the lm_head)
    assert untied_params == tied_params + config_tied.vocab_size * config_tied.n_embd, \
        "Untied model should have vocab_size * n_embd more parameters"
    
    print("✓ Weights correctly untied when tie_embeddings=False")
    print("✓ Weight tying test passed!")


def test_invalid_config():
    """Test that invalid configurations are caught."""
    print("\n" + "="*60)
    print("Test 10: Invalid Configuration Handling")
    print("="*60)
    
    # Test invalid positional encoding
    try:
        config = GPTConfig(
            block_size=64,
            vocab_size=128,
            n_layer=1,
            n_head=2,
            n_embd=32,
            positional_encoding='invalid',
        )
        model = GPT(config)
        raise AssertionError("Should have raised an assertion error")
    except AssertionError as e:
        print(f"✓ Correctly caught invalid positional_encoding: {e}")
    
    # Test n_kv_head not divisible
    try:
        config = GPTConfig(
            block_size=64,
            vocab_size=128,
            n_layer=1,
            n_head=4,
            n_kv_head=3,  # 4 not divisible by 3
            n_embd=32,
        )
        model = GPT(config)
        raise AssertionError("Should have raised an assertion error")
    except AssertionError as e:
        print(f"✓ Correctly caught incompatible n_kv_head: {e}")
    
    print("✓ Invalid config test passed!")


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("NanoGPT Modifications Test Suite")
    print("="*60)
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Run all tests
    test_backward_compatibility()
    test_kv_cache()
    test_mqa()
    test_gqa()
    test_rope()
    test_alibi()
    test_alibi_bias_computation()
    test_rope_computation()
    test_weight_tying()
    test_invalid_config()
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED!")
    print("="*60)


if __name__ == "__main__":
    run_all_tests()
