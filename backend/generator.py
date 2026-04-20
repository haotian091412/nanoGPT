"""
GPT-2 文本生成模块 - 支持多随机种子生成
"""
import os
import torch
import tiktoken
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from transformers import GPT2LMHeadModel


@dataclass
class GenerationResult:
    seed: int
    prompt: str
    generated_text: str
    tokens: List[str]
    token_ids: List[int]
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
    
    def tokenize_with_surfaces(self, text: str) -> List[str]:
        tokens = self.encode(text)
        surfaces = []
        for idx, token_id in enumerate(tokens):
            surfaces.append(self.decode([token_id]))
        return surfaces
    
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
        
        input_ids = self.encode(prompt)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        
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
        
        tokens_with_surfaces = self.tokenize_with_surfaces(generated_text)
        
        return GenerationResult(
            seed=seed,
            prompt=prompt,
            generated_text=generated_text,
            tokens=tokens_with_surfaces,
            token_ids=generated_ids,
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
