"""
GPT-2 文本生成模块 - 支持多随机种子生成
"""
import os
import torch
import tiktoken
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
from transformers import GPT2LMHeadModel


@dataclass
class TokenSpan:
    token_id: int
    start: int
    end: int
    is_common: bool = False


@dataclass
class GenerationResult:
    seed: int
    prompt: str
    generated_text: str
    token_ids: List[int]
    token_spans: List[TokenSpan]
    prompt_token_count: int
    generated_token_count: int
    generation_config: Dict[str, Any]


class GPT2Generator:
    def __init__(self, model_type: str = 'gpt2', device: Optional[str] = None):
        self.model_type = model_type
        
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        
        self.device = device
        print(f"Using device: {device}")
        
        print(f"Loading GPT-2 model: {model_type}")
        self.model = GPT2LMHeadModel.from_pretrained(model_type)
        self.model.to(device)
        self.model.eval()
        
        self.tokenizer = tiktoken.get_encoding("gpt2")
        
        self.eot_token = "<|endoftext|>"
    
    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    
    def decode(self, tokens: List[int]) -> str:
        return self.tokenizer.decode(tokens)
    
    def get_token_spans(self, text: str, token_ids: List[int]) -> List[TokenSpan]:
        spans = []
        current_pos = 0
        decoded_so_far = ""
        
        for i, token_id in enumerate(token_ids):
            token_text = self.decode([token_id])
            
            full_text_up_to = self.decode(token_ids[:i+1])
            
            start = len(decoded_so_far)
            end = len(full_text_up_to)
            
            decoded_so_far = full_text_up_to
            
            spans.append(TokenSpan(
                token_id=token_id,
                start=start,
                end=end,
                is_common=False
            ))
        
        return spans
    
    def generate(
        self,
        prompt: str,
        seed: int,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 200,
        top_p: float = 0.95,
    ) -> GenerationResult:
        torch.manual_seed(seed)
        if self.device == 'cuda':
            torch.cuda.manual_seed(seed)
        
        prompt_token_ids = self.encode(prompt)
        prompt_token_count = len(prompt_token_ids)
        
        input_tensor = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                input_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eot_token,
            )
        
        generated_ids = outputs[0].tolist()
        generated_text = self.decode(generated_ids)
        
        token_spans = self.get_token_spans(generated_text, generated_ids)
        
        generated_token_count = len(generated_ids) - prompt_token_count
        
        return GenerationResult(
            seed=seed,
            prompt=prompt,
            generated_text=generated_text,
            token_ids=generated_ids,
            token_spans=token_spans,
            prompt_token_count=prompt_token_count,
            generated_token_count=generated_token_count,
            generation_config={
                'max_new_tokens': max_new_tokens,
                'temperature': temperature,
                'top_k': top_k,
                'top_p': top_p,
                'model_type': self.model_type,
            }
        )
    
    def generate_multiple_seeds(
        self,
        prompt: str,
        seeds: List[int],
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 200,
    ) -> List[GenerationResult]:
        results = []
        for seed in seeds:
            print(f"Generating with seed {seed}...")
            result = self.generate(
                prompt=prompt,
                seed=seed,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
            results.append(result)
        return results
