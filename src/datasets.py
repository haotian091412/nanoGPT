import os
import math
import random
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Iterator, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info


@dataclass
class DataLoaderConfig:
    block_size: int = 1024
    batch_size: int = 12
    shuffle: bool = True
    shuffle_buffer_size: int = 10000
    seed: int = 1337
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = True
    prefetch_factor: int = 2
    persistent_workers: bool = False


@dataclass
class DatasetInfo:
    name: str
    path: str
    weight: float = 1.0
    split: str = "train"


class StreamingDataset(IterableDataset):
    def __init__(
        self,
        datasets: List[DatasetInfo],
        block_size: int,
        shuffle: bool = True,
        shuffle_buffer_size: int = 10000,
        seed: int = 1337,
        token_dtype: np.dtype = np.uint16,
        epoch: int = 0,
    ):
        self.datasets = datasets
        self.block_size = block_size
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.token_dtype = token_dtype
        self.epoch = epoch
        
        self._validate_datasets()
        self._total_tokens = self._calculate_total_tokens()
        self._total_examples = self._total_tokens // (self.block_size + 1)
    
    def _validate_datasets(self) -> None:
        for ds in self.datasets:
            bin_path = os.path.join(ds.path, f"{ds.split}.bin")
            if not os.path.exists(bin_path):
                raise FileNotFoundError(f"Dataset file not found: {bin_path}")
    
    def _calculate_total_tokens(self) -> int:
        total = 0
        for ds in self.datasets:
            bin_path = os.path.join(ds.path, f"{ds.split}.bin")
            file_size = os.path.getsize(bin_path)
            tokens = file_size // np.dtype(self.token_dtype).itemsize
            total += int(tokens * ds.weight)
        return total
    
    def _get_dataset_tokens(self, ds: DatasetInfo) -> int:
        bin_path = os.path.join(ds.path, f"{ds.split}.bin")
        file_size = os.path.getsize(bin_path)
        return file_size // np.dtype(self.token_dtype).itemsize
    
    def __len__(self) -> int:
        return self._total_examples
    
    def _worker_init_fn(self, worker_id: int) -> None:
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_seed = self.seed + worker_info.id + self.epoch * 1000
            random.seed(worker_seed)
            np.random.seed(worker_seed)
    
    def _stream_tokens_from_dataset(self, ds: DatasetInfo) -> Iterator[int]:
        bin_path = os.path.join(ds.path, f"{ds.split}.bin")
        total_tokens = self._get_dataset_tokens(ds)
        
        if self.shuffle:
            indices = list(range(total_tokens - self.block_size))
            random.shuffle(indices)
            
            for start_idx in indices:
                data = np.memmap(bin_path, dtype=self.token_dtype, mode='r', 
                                 offset=start_idx * np.dtype(self.token_dtype).itemsize,
                                 shape=(self.block_size + 1,))
                for token in data:
                    yield int(token)
        else:
            chunk_size = self.block_size * 100
            for start in range(0, total_tokens, chunk_size):
                end = min(start + chunk_size, total_tokens)
                data = np.memmap(bin_path, dtype=self.token_dtype, mode='r',
                                 offset=start * np.dtype(self.token_dtype).itemsize,
                                 shape=(end - start,))
                for token in data:
                    yield int(token)
    
    def _weighted_dataset_iterator(self) -> Iterator[Tuple[DatasetInfo, Iterator[int]]]:
        total_weight = sum(ds.weight for ds in self.datasets)
        weights = [ds.weight / total_weight for ds in self.datasets]
        
        while True:
            selected_idx = random.choices(range(len(self.datasets)), weights=weights, k=1)[0]
            selected_ds = self.datasets[selected_idx]
            token_stream = self._stream_tokens_from_dataset(selected_ds)
            yield selected_ds, token_stream
    
    def _shuffle_buffer_iterator(self, token_iterator: Iterator[int]) -> Iterator[List[int]]:
        buffer: List[List[int]] = []
        
        for tokens in self._chunk_iterator(token_iterator):
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(tokens)
            else:
                idx = random.randint(0, self.shuffle_buffer_size - 1)
                yield buffer[idx]
                buffer[idx] = tokens
        
        while buffer:
            idx = random.randint(0, len(buffer) - 1)
            yield buffer.pop(idx)
    
    def _chunk_iterator(self, token_iterator: Iterator[int]) -> Iterator[List[int]]:
        chunk: List[int] = []
        for token in token_iterator:
            chunk.append(token)
            if len(chunk) == self.block_size + 1:
                yield chunk
                chunk = []
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = get_worker_info()
        
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            worker_seed = self.seed + worker_id + self.epoch * 1000
            random.seed(worker_seed)
            np.random.seed(worker_seed)
        else:
            random.seed(self.seed + self.epoch * 1000)
            np.random.seed(self.seed + self.epoch * 1000)
        
        if self.shuffle and self.shuffle_buffer_size > 0:
            all_tokens = self._combined_token_iterator()
            for chunk in self._shuffle_buffer_iterator(all_tokens):
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield {'input_ids': x, 'labels': y}
        else:
            all_tokens = self._combined_token_iterator()
            for chunk in self._chunk_iterator(all_tokens):
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield {'input_ids': x, 'labels': y}
    
    def _combined_token_iterator(self) -> Iterator[int]:
        if len(self.datasets) == 1:
            ds = self.datasets[0]
            yield from self._stream_tokens_from_dataset(ds)
        else:
            total_weight = sum(ds.weight for ds in self.datasets)
            weights = [ds.weight / total_weight for ds in self.datasets]
            
            dataset_iterators = {
                i: iter(self._stream_tokens_from_dataset(ds)) 
                for i, ds in enumerate(self.datasets)
            }
            
            while True:
                selected_idx = random.choices(range(len(self.datasets)), weights=weights, k=1)[0]
                try:
                    token = next(dataset_iterators[selected_idx])
                    yield token
                except StopIteration:
                    dataset_iterators[selected_idx] = iter(
                        self._stream_tokens_from_dataset(self.datasets[selected_idx])
                    )
                    token = next(dataset_iterators[selected_idx])
                    yield token


class SimpleStreamingDataset(IterableDataset):
    def __init__(
        self,
        data_path: str,
        block_size: int,
        split: str = "train",
        shuffle: bool = True,
        seed: int = 1337,
        token_dtype: np.dtype = np.uint16,
    ):
        self.data_path = data_path
        self.block_size = block_size
        self.split = split
        self.shuffle = shuffle
        self.seed = seed
        self.token_dtype = token_dtype
        
        self.bin_path = os.path.join(data_path, f"{split}.bin")
        if not os.path.exists(self.bin_path):
            raise FileNotFoundError(f"Dataset file not found: {self.bin_path}")
        
        file_size = os.path.getsize(self.bin_path)
        self.total_tokens = file_size // np.dtype(token_dtype).itemsize
        self.total_examples = self.total_tokens // (block_size + 1)
    
    def __len__(self) -> int:
        return self.total_examples
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = get_worker_info()
        
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            examples_per_worker = self.total_examples // num_workers
            start_example = worker_id * examples_per_worker
            end_example = (worker_id + 1) * examples_per_worker if worker_id < num_workers - 1 else self.total_examples
        else:
            start_example = 0
            end_example = self.total_examples
        
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            indices = rng.permutation(self.total_examples)
            indices = indices[start_example:end_example]
        else:
            indices = np.arange(start_example, end_example)
        
        for idx in indices:
            start_token = idx * (self.block_size + 1)
            data = np.memmap(
                self.bin_path, 
                dtype=self.token_dtype, 
                mode='r',
                offset=start_token * np.dtype(self.token_dtype).itemsize,
                shape=(self.block_size + 1,)
            )
            
            x = torch.tensor(data[:-1].astype(np.int64), dtype=torch.long)
            y = torch.tensor(data[1:].astype(np.int64), dtype=torch.long)
            yield {'input_ids': x, 'labels': y}


def create_data_loaders(
    config: DataLoaderConfig,
    train_datasets: Optional[List[DatasetInfo]] = None,
    val_datasets: Optional[List[DatasetInfo]] = None,
    train_data_path: Optional[str] = None,
    val_data_path: Optional[str] = None,
    use_streaming: bool = True,
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> Tuple[Optional[DataLoader], Optional[DataLoader]]:
    train_loader = None
    val_loader = None
    
    def worker_init_fn(worker_id):
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_seed = config.seed + worker_info.id + ddp_rank * 1000
            random.seed(worker_seed)
            np.random.seed(worker_seed)
            torch.manual_seed(worker_seed)
    
    if train_datasets or train_data_path:
        if use_streaming:
            if train_datasets:
                train_dataset = StreamingDataset(
                    datasets=train_datasets,
                    block_size=config.block_size,
                    shuffle=config.shuffle,
                    shuffle_buffer_size=config.shuffle_buffer_size,
                    seed=config.seed + ddp_rank,
                )
            else:
                train_dataset = SimpleStreamingDataset(
                    data_path=train_data_path,
                    block_size=config.block_size,
                    split="train",
                    shuffle=config.shuffle,
                    seed=config.seed + ddp_rank,
                )
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                pin_memory=config.pin_memory,
                drop_last=config.drop_last,
                worker_init_fn=worker_init_fn if config.num_workers > 0 else None,
                prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
                persistent_workers=config.persistent_workers if config.num_workers > 0 else False,
            )
        else:
            train_bin = os.path.join(train_data_path if train_data_path else train_datasets[0].path, 'train.bin')
            train_data = np.memmap(train_bin, dtype=np.uint16, mode='r')
            
            class InMemoryDataset(torch.utils.data.Dataset):
                def __init__(self, data, block_size, seed):
                    self.data = data
                    self.block_size = block_size
                    self.seed = seed
                    self.rng = np.random.default_rng(seed)
                
                def __len__(self):
                    return len(self.data) // (block_size + 1)
                
                def __getitem__(self, idx):
                    if config.shuffle:
                        idx = self.rng.integers(0, len(self))
                    start = idx * (self.block_size + 1)
                    x = torch.tensor(self.data[start:start+block_size].astype(np.int64), dtype=torch.long)
                    y = torch.tensor(self.data[start+1:start+block_size+1].astype(np.int64), dtype=torch.long)
                    return {'input_ids': x, 'labels': y}
            
            train_dataset = InMemoryDataset(train_data, config.block_size, config.seed + ddp_rank)
            train_sampler = torch.utils.data.DistributedSampler(
                train_dataset,
                num_replicas=ddp_world_size,
                rank=ddp_rank,
                shuffle=config.shuffle,
                seed=config.seed,
            ) if ddp_world_size > 1 else None
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=config.batch_size,
                sampler=train_sampler,
                shuffle=(train_sampler is None and config.shuffle),
                num_workers=config.num_workers,
                pin_memory=config.pin_memory,
                drop_last=config.drop_last,
                worker_init_fn=worker_init_fn,
            )
    
    if val_datasets or val_data_path:
        if use_streaming:
            if val_datasets:
                val_dataset = StreamingDataset(
                    datasets=val_datasets,
                    block_size=config.block_size,
                    shuffle=False,
                    shuffle_buffer_size=0,
                    seed=config.seed,
                )
            else:
                val_dataset = SimpleStreamingDataset(
                    data_path=val_data_path,
                    block_size=config.block_size,
                    split="val",
                    shuffle=False,
                    seed=config.seed,
                )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                pin_memory=config.pin_memory,
                drop_last=False,
            )
        else:
            val_bin = os.path.join(val_data_path if val_data_path else val_datasets[0].path, 'val.bin')
            val_data = np.memmap(val_bin, dtype=np.uint16, mode='r')
            
            class ValDataset(torch.utils.data.Dataset):
                def __init__(self, data, block_size):
                    self.data = data
                    self.block_size = block_size
                
                def __len__(self):
                    return len(self.data) // (block_size + 1)
                
                def __getitem__(self, idx):
                    start = idx * (self.block_size + 1)
                    x = torch.tensor(self.data[start:start+block_size].astype(np.int64), dtype=torch.long)
                    y = torch.tensor(self.data[start+1:start+block_size+1].astype(np.int64), dtype=torch.long)
                    return {'input_ids': x, 'labels': y}
            
            val_dataset = ValDataset(val_data, config.block_size)
            val_loader = DataLoader(
                val_dataset,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=config.pin_memory,
                drop_last=False,
            )
    
    return train_loader, val_loader
