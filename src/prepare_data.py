import os
import sys
import json
import pickle
import argparse
from pathlib import Path
from typing import List, Optional, Dict, Any, Iterator, Tuple
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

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


@dataclass
class PrepareConfig:
    input_files: List[str] = field(default_factory=list)
    input_dir: Optional[str] = None
    output_dir: str = "data/custom"
    tokenizer: str = "gpt2"
    train_tokenizer: bool = False
    vocab_size: int = 50257
    min_frequency: int = 2
    special_tokens: List[str] = field(default_factory=lambda: ['<|endoftext|>'])
    val_ratio: float = 0.05
    seed: int = 1337
    chunk_size: int = 1024 * 1024
    show_progress: bool = True
    file_pattern: str = "*.txt"


def find_text_files(directory: str, pattern: str = "*.txt") -> List[str]:
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    files = list(dir_path.rglob(pattern))
    return [str(f) for f in files]


def read_file_chunks(file_path: str, chunk_size: int = 1024 * 1024) -> Iterator[str]:
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


def read_all_texts(files: List[str], chunk_size: int = 1024 * 1024) -> Iterator[str]:
    for file_path in files:
        yield from read_file_chunks(file_path, chunk_size)


def train_custom_tokenizer(
    texts: Iterator[str],
    vocab_size: int,
    special_tokens: List[str],
    min_frequency: int,
    output_dir: str,
    show_progress: bool = True,
) -> Tuple[Dict[str, int], List[Tuple[str, str]], Dict[str, Any]]:
    if not TOKENIZERS_AVAILABLE:
        raise ImportError(
            "huggingface tokenizers library is required for training custom tokenizer. "
            "Install it with: pip install tokenizers"
        )
    
    tokenizer = HFTokenizer(BPE(unk_token=None))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True, use_regex=True)
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=show_progress,
    )
    
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.post_processor = ByteLevelProcessor(trim_offsets=True)
    
    vocab = tokenizer.get_vocab()
    
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save(os.path.join(output_dir, 'tokenizer.json'))
    
    with open(os.path.join(output_dir, 'vocab.json'), 'w', encoding='utf-8') as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)
    
    meta = {
        'vocab_size': tokenizer.get_vocab_size(),
        'eot_token': vocab.get('<|endoftext|>', 50256) if '<|endoftext|>' in vocab else 0,
        'special_tokens': {tok: vocab.get(tok, i) for i, tok in enumerate(special_tokens)},
    }
    
    with open(os.path.join(output_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    
    return vocab, [], meta


def get_tiktoken_encoding(tokenizer_name: str):
    if not TIKTOKEN_AVAILABLE:
        raise ImportError(
            "tiktoken is required. Install it with: pip install tiktoken"
        )
    return tiktoken.get_encoding(tokenizer_name)


def encode_text_with_tiktoken(text: str, encoding, add_eot: bool = True) -> List[int]:
    tokens = encoding.encode_ordinary(text)
    if add_eot:
        tokens.append(encoding.eot_token)
    return tokens


def split_train_val(
    files: List[str],
    val_ratio: float = 0.05,
    seed: int = 1337,
) -> Tuple[List[str], List[str]]:
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(files)
    
    n_val = max(1, int(len(shuffled) * val_ratio))
    val_files = shuffled[:n_val].tolist()
    train_files = shuffled[n_val:].tolist()
    
    return train_files, val_files


def process_files_to_bin(
    files: List[str],
    output_path: str,
    encoding,
    chunk_size: int = 1024 * 1024,
    show_progress: bool = True,
    token_dtype: np.dtype = np.uint16,
) -> int:
    all_tokens: List[int] = []
    total_chars = 0
    
    if show_progress:
        files = tqdm(files, desc="Processing files")
    
    for file_path in files:
        for chunk in read_file_chunks(file_path, chunk_size):
            total_chars += len(chunk)
            tokens = encode_text_with_tiktoken(chunk, encoding)
            all_tokens.extend(tokens)
    
    arr = np.array(all_tokens, dtype=token_dtype)
    arr.tofile(output_path)
    
    return len(all_tokens)


def process_files_streaming_to_bin(
    files: List[str],
    output_path: str,
    encoding,
    chunk_size: int = 1024 * 1024,
    buffer_size: int = 1000000,
    show_progress: bool = True,
    token_dtype: np.dtype = np.uint16,
) -> int:
    buffer: List[int] = []
    total_tokens = 0
    
    mode = 'w+'
    
    if show_progress:
        files = tqdm(files, desc="Processing files (streaming)")
    
    with open(output_path, 'wb') as f:
        for file_path in files:
            for chunk in read_file_chunks(file_path, chunk_size):
                tokens = encode_text_with_tiktoken(chunk, encoding)
                buffer.extend(tokens)
                
                if len(buffer) >= buffer_size:
                    arr = np.array(buffer, dtype=token_dtype)
                    f.write(arr.tobytes())
                    total_tokens += len(buffer)
                    buffer = []
        
        if buffer:
            arr = np.array(buffer, dtype=token_dtype)
            f.write(arr.tobytes())
            total_tokens += len(buffer)
    
    return total_tokens


def prepare_data(config: PrepareConfig) -> Dict[str, Any]:
    if config.input_dir:
        config.input_files = find_text_files(config.input_dir, config.file_pattern)
    
    if not config.input_files:
        raise ValueError("No input files specified. Use --input_files or --input_dir")
    
    print(f"Found {len(config.input_files)} input files")
    
    train_files, val_files = split_train_val(
        config.input_files,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )
    
    print(f"Train: {len(train_files)} files, Val: {len(val_files)} files")
    
    os.makedirs(config.output_dir, exist_ok=True)
    
    encoding = None
    meta = {}
    
    if config.train_tokenizer:
        if not TOKENIZERS_AVAILABLE:
            raise ImportError(
                "huggingface tokenizers library is required for training custom tokenizer. "
                "Install it with: pip install tokenizers"
            )
        
        print(f"Training custom tokenizer with vocab_size={config.vocab_size}...")
        texts = read_all_texts(train_files, config.chunk_size)
        vocab, merges, meta = train_custom_tokenizer(
            texts=texts,
            vocab_size=config.vocab_size,
            special_tokens=config.special_tokens,
            min_frequency=config.min_frequency,
            output_dir=config.output_dir,
            show_progress=config.show_progress,
        )
        print(f"Custom tokenizer saved to {config.output_dir}")
        
        if TIKTOKEN_AVAILABLE:
            try:
                tokenizer_path = os.path.join(config.output_dir, 'tokenizer.json')
                if os.path.exists(tokenizer_path):
                    hf_tokenizer = HFTokenizer.from_file(tokenizer_path)
                    vocab = hf_tokenizer.get_vocab()
                    
                    mergeable_ranks = {}
                    for token, idx in vocab.items():
                        if isinstance(token, str):
                            try:
                                bytes_token = bytes.fromhex(token)
                            except ValueError:
                                bytes_token = token.encode('utf-8')
                            mergeable_ranks[bytes_token] = idx
                    
                    pat_str = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
                    
                    special_tokens_dict = {}
                    for tok in config.special_tokens:
                        if tok in vocab:
                            special_tokens_dict[tok] = vocab[tok]
                    
                    encoding = tiktoken.Encoding(
                        name="custom",
                        pat_str=pat_str,
                        mergeable_ranks=mergeable_ranks,
                        special_tokens=special_tokens_dict,
                    )
            except Exception as e:
                print(f"Warning: Could not create tiktoken encoding from custom tokenizer: {e}")
                print("Using gpt2 tokenizer instead for encoding...")
                encoding = get_tiktoken_encoding("gpt2")
    else:
        print(f"Using pre-trained tokenizer: {config.tokenizer}")
        encoding = get_tiktoken_encoding(config.tokenizer)
        meta = {
            'vocab_size': encoding.n_vocab,
            'eot_token': encoding.eot_token,
            'tokenizer_name': config.tokenizer,
        }
    
    train_bin = os.path.join(config.output_dir, 'train.bin')
    val_bin = os.path.join(config.output_dir, 'val.bin')
    
    print(f"Processing training data...")
    train_tokens = process_files_streaming_to_bin(
        files=train_files,
        output_path=train_bin,
        encoding=encoding,
        chunk_size=config.chunk_size,
        show_progress=config.show_progress,
    )
    print(f"Train: {train_tokens:,} tokens")
    
    print(f"Processing validation data...")
    val_tokens = process_files_streaming_to_bin(
        files=val_files,
        output_path=val_bin,
        encoding=encoding,
        chunk_size=config.chunk_size,
        show_progress=config.show_progress,
    )
    print(f"Val: {val_tokens:,} tokens")
    
    meta['train_tokens'] = train_tokens
    meta['val_tokens'] = val_tokens
    meta['train_files'] = len(train_files)
    meta['val_files'] = len(val_files)
    meta['val_ratio'] = config.val_ratio
    meta['seed'] = config.seed
    
    meta_path = os.path.join(config.output_dir, 'meta.pkl')
    with open(meta_path, 'wb') as f:
        pickle.dump(meta, f)
    
    print(f"\nData preparation complete!")
    print(f"Output directory: {config.output_dir}")
    print(f"  - train.bin: {train_tokens:,} tokens")
    print(f"  - val.bin: {val_tokens:,} tokens")
    print(f"  - meta.pkl: metadata")
    
    return meta


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for training")
    
    parser.add_argument("--input_files", type=str, nargs='*', default=[],
                        help="List of input text files")
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Directory containing text files (will search recursively)")
    parser.add_argument("--file_pattern", type=str, default="*.txt",
                        help="Glob pattern for finding text files in input_dir")
    parser.add_argument("--output_dir", type=str, default="data/custom",
                        help="Output directory for processed data")
    
    parser.add_argument("--tokenizer", type=str, default="gpt2",
                        help="Pre-trained tokenizer name (e.g., gpt2, cl100k_base)")
    parser.add_argument("--train_tokenizer", action="store_true",
                        help="Train a custom BPE tokenizer on the input data")
    parser.add_argument("--vocab_size", type=int, default=50257,
                        help="Vocabulary size for custom tokenizer")
    parser.add_argument("--min_frequency", type=int, default=2,
                        help="Minimum frequency for BPE merges")
    
    parser.add_argument("--val_ratio", type=float, default=0.05,
                        help="Ratio of data to use for validation")
    parser.add_argument("--seed", type=int, default=1337,
                        help="Random seed for reproducibility")
    parser.add_argument("--chunk_size", type=int, default=1024 * 1024,
                        help="Chunk size for reading files")
    
    args = parser.parse_args()
    
    config = PrepareConfig(
        input_files=args.input_files,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        tokenizer=args.tokenizer,
        train_tokenizer=args.train_tokenizer,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        val_ratio=args.val_ratio,
        seed=args.seed,
        chunk_size=args.chunk_size,
        file_pattern=args.file_pattern,
    )
    
    prepare_data(config)


if __name__ == "__main__":
    main()
