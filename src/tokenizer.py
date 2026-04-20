import os
import json
import pickle
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Iterator

import numpy as np

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

try:
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.processors import ByteLevel as ByteLevelProcessor
    TOKENIZERS_AVAILABLE = True
except ImportError:
    TOKENIZERS_AVAILABLE = False


class Tokenizer:
    def __init__(
        self,
        encoding_name: Optional[str] = None,
        vocab_path: Optional[str] = None,
        merges_path: Optional[str] = None,
        special_tokens: Optional[Dict[str, int]] = None,
        pat_str: Optional[str] = None,
    ):
        if not TIKTOKEN_AVAILABLE:
            raise ImportError(
                "tiktoken is required for Tokenizer. "
                "Install it with: pip install tiktoken"
            )
        
        self.encoding_name = encoding_name
        self.vocab_path = vocab_path
        self.merges_path = merges_path
        self.special_tokens = special_tokens or {}
        self.pat_str = pat_str
        self._enc: Optional[tiktoken.Encoding] = None
        
        if encoding_name:
            self._load_pretrained(encoding_name)
        elif vocab_path and merges_path:
            self._load_custom(vocab_path, merges_path, special_tokens, pat_str)
    
    def _load_pretrained(self, encoding_name: str) -> None:
        self._enc = tiktoken.get_encoding(encoding_name)
        self._eot_token = self._enc.eot_token
    
    def _load_custom(
        self,
        vocab_path: str,
        merges_path: str,
        special_tokens: Optional[Dict[str, int]] = None,
        pat_str: Optional[str] = None,
    ) -> None:
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        
        with open(merges_path, 'r', encoding='utf-8') as f:
            merges_lines = f.read().split('\n')
            merges = []
            for line in merges_lines:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split()
                    if len(parts) == 2:
                        merges.append((parts[0], parts[1]))
        
        mergeable_ranks = {}
        for token, idx in vocab.items():
            if isinstance(token, str):
                try:
                    bytes_token = bytes.fromhex(token)
                except ValueError:
                    bytes_token = token.encode('utf-8')
                mergeable_ranks[bytes_token] = idx
        
        if pat_str is None:
            pat_str = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
        
        all_special_tokens = special_tokens or {}
        max_mergeable = max(mergeable_ranks.values()) if mergeable_ranks else -1
        
        for token, idx in all_special_tokens.items():
            if idx > max_mergeable:
                max_mergeable = idx
        
        self._enc = tiktoken.Encoding(
            name=Path(vocab_path).stem,
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=all_special_tokens,
        )
        
        eot_candidates = ['<|endoftext|>', '<EOS>', '<eos>', '<|end_of_text|>']
        self._eot_token = None
        for candidate in eot_candidates:
            if candidate in all_special_tokens:
                self._eot_token = all_special_tokens[candidate]
                break
        
        if self._eot_token is None:
            self._eot_token = max_mergeable + 1 if all_special_tokens else 50256
    
    @property
    def vocab_size(self) -> int:
        if self._enc is None:
            return 0
        return self._enc.n_vocab
    
    @property
    def eot_token(self) -> int:
        return self._eot_token
    
    def encode(
        self,
        text: str,
        allowed_special: Optional[Union[str, set]] = None,
        disallowed_special: Union[str, set] = "all",
    ) -> List[int]:
        if self._enc is None:
            raise RuntimeError("Tokenizer not initialized")
        return self._enc.encode(text, allowed_special=allowed_special, disallowed_special=disallowed_special)
    
    def encode_ordinary(self, text: str) -> List[int]:
        if self._enc is None:
            raise RuntimeError("Tokenizer not initialized")
        return self._enc.encode_ordinary(text)
    
    def decode(self, tokens: List[int]) -> str:
        if self._enc is None:
            raise RuntimeError("Tokenizer not initialized")
        return self._enc.decode(tokens)
    
    def decode_single(self, token: int) -> str:
        if self._enc is None:
            raise RuntimeError("Tokenizer not initialized")
        return self._enc.decode([token])
    
    def save(
        self,
        vocab_path: str,
        merges_path: str,
        meta_path: Optional[str] = None,
    ) -> None:
        if self._enc is None:
            raise RuntimeError("Tokenizer not initialized")
        
        vocab = {}
        for bytes_token, idx in self._enc._mergeable_ranks.items():
            if isinstance(bytes_token, bytes):
                vocab[bytes_token.hex()] = idx
            else:
                vocab[str(bytes_token)] = idx
        
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(vocab, f, indent=2, ensure_ascii=False)
        
        sorted_merges = sorted(self._enc._mergeable_ranks.items(), key=lambda x: x[1])
        merge_pairs = []
        token_map = {}
        
        for bytes_token, idx in sorted_merges:
            if isinstance(bytes_token, bytes):
                token_repr = bytes_token.hex()
            else:
                token_repr = str(bytes_token)
            token_map[idx] = token_repr
        
        with open(merges_path, 'w', encoding='utf-8') as f:
            f.write("# version: 0.2\n")
            f.write(f"# vocab_size: {self.vocab_size}\n")
            for pair in merge_pairs:
                f.write(f"{pair[0]} {pair[1]}\n")
        
        if meta_path:
            meta = {
                'vocab_size': self.vocab_size,
                'eot_token': self._eot_token,
                'special_tokens': self.special_tokens,
                'pat_str': self._enc._pat_str if hasattr(self._enc, '_pat_str') else None,
            }
            with open(meta_path, 'wb') as f:
                pickle.dump(meta, f)
    
    @classmethod
    def train(
        cls,
        texts: Union[List[str], Iterator[str], List[str]],
        vocab_size: int = 50257,
        special_tokens: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        min_frequency: int = 2,
        show_progress: bool = True,
    ) -> 'Tokenizer':
        if not TOKENIZERS_AVAILABLE:
            raise ImportError(
                "huggingface tokenizers library is required for training custom tokenizer. "
                "Install it with: pip install tokenizers"
            )
        
        if special_tokens is None:
            special_tokens = ['<|endoftext|>']
        
        tokenizer = HFTokenizer(BPE(unk_token=None))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True, use_regex=True)
        
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=show_progress,
        )
        
        if isinstance(texts, (list, tuple)):
            tokenizer.train_from_iterator(texts, trainer=trainer)
        else:
            tokenizer.train_from_iterator(texts, trainer=trainer)
        
        tokenizer.post_processor = ByteLevelProcessor(trim_offsets=True)
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            tokenizer.save(os.path.join(output_dir, 'tokenizer.json'))
            
            vocab = tokenizer.get_vocab()
            vocab_path = os.path.join(output_dir, 'vocab.json')
            with open(vocab_path, 'w', encoding='utf-8') as f:
                json.dump(vocab, f, indent=2, ensure_ascii=False)
            
            merges_path = os.path.join(output_dir, 'merges.txt')
            tokenizer.model.save(output_dir)
            
            meta = {
                'vocab_size': tokenizer.get_vocab_size(),
                'eot_token': vocab.get('<|endoftext|>', 50256) if '<|endoftext|>' in vocab else 0,
                'special_tokens': {tok: vocab.get(tok, i) for i, tok in enumerate(special_tokens)},
            }
            with open(os.path.join(output_dir, 'meta.pkl'), 'wb') as f:
                pickle.dump(meta, f)
        
        return cls._from_hf_tokenizer(tokenizer, special_tokens)
    
    @classmethod
    def train_from_files(
        cls,
        file_paths: List[str],
        vocab_size: int = 50257,
        special_tokens: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        min_frequency: int = 2,
        show_progress: bool = True,
        chunk_size: int = 10000,
    ) -> 'Tokenizer':
        def text_iterator():
            for file_path in file_paths:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    while True:
                        chunk = f.read(chunk_size)
                        if not chunk:
                            break
                        yield chunk
        
        return cls.train(
            texts=text_iterator(),
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            output_dir=output_dir,
            min_frequency=min_frequency,
            show_progress=show_progress,
        )
    
    @classmethod
    def _from_hf_tokenizer(
        cls,
        hf_tokenizer: Any,
        special_tokens: Optional[List[str]] = None,
    ) -> 'Tokenizer':
        instance = cls.__new__(cls)
        instance.encoding_name = None
        instance.vocab_path = None
        instance.merges_path = None
        
        vocab = hf_tokenizer.get_vocab()
        special_tokens_dict = {}
        if special_tokens:
            for tok in special_tokens:
                if tok in vocab:
                    special_tokens_dict[tok] = vocab[tok]
        
        instance.special_tokens = special_tokens_dict
        instance._enc = None
        
        instance._eot_token = special_tokens_dict.get('<|endoftext|>', 50256)
        
        return instance
    
    def get_tiktoken_encoding(self) -> Optional[tiktoken.Encoding]:
        return self._enc


def get_tokenizer(
    name: str = "gpt2",
    vocab_path: Optional[str] = None,
    merges_path: Optional[str] = None,
) -> Tokenizer:
    if vocab_path and merges_path:
        return Tokenizer(vocab_path=vocab_path, merges_path=merges_path)
    return Tokenizer(encoding_name=name)
