"""
This training script uses the new streaming data loader for large-scale training.
It supports:
- Streaming data loading (no need to load entire dataset into memory)
- Multiple datasets with weighted sampling
- Proper shuffle and seed control for reproducibility
- BPE tokenizer support (tiktoken)

To run on a single GPU:
$ python train_streaming.py --batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node:
$ torchrun --standalone --nproc_per_node=4 train_streaming.py
"""

import os
import sys
import time
import math
import pickle
import argparse
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.datasets import (
    DataLoaderConfig, 
    DatasetInfo, 
    create_data_loaders,
    SimpleStreamingDataset,
)


@dataclass
class TrainConfig:
    out_dir: str = 'out'
    eval_interval: int = 2000
    log_interval: int = 1
    eval_iters: int = 200
    eval_only: bool = False
    always_save_checkpoint: bool = True
    init_from: str = 'scratch'
    
    wandb_log: bool = False
    wandb_project: str = 'owt'
    wandb_run_name: str = 'gpt2'
    
    dataset: str = 'shakespeare'
    datasets: Optional[List[str]] = None
    dataset_weights: Optional[List[float]] = None
    
    gradient_accumulation_steps: int = 5 * 8
    batch_size: int = 12
    block_size: int = 1024
    
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = False
    
    learning_rate: float = 6e-4
    max_iters: int = 600000
    weight_decay: float = 1e-1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    
    decay_lr: bool = True
    warmup_iters: int = 2000
    lr_decay_iters: int = 600000
    min_lr: float = 6e-5
    
    backend: str = 'nccl'
    device: str = 'cuda'
    dtype: str = 'bfloat16'
    compile: bool = True
    
    use_streaming: bool = True
    shuffle: bool = True
    shuffle_buffer_size: int = 10000
    seed: int = 1337
    num_workers: int = 0
    
    tokenizer: str = 'gpt2'
    vocab_path: Optional[str] = None
    merges_path: Optional[str] = None


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description='Train GPT with streaming data loader')
    
    parser.add_argument('--out_dir', type=str, default='out')
    parser.add_argument('--eval_interval', type=int, default=2000)
    parser.add_argument('--log_interval', type=int, default=1)
    parser.add_argument('--eval_iters', type=int, default=200)
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--no_always_save_checkpoint', action='store_false', dest='always_save_checkpoint')
    parser.add_argument('--init_from', type=str, default='scratch', choices=['scratch', 'resume', 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'])
    
    parser.add_argument('--wandb_log', action='store_true')
    parser.add_argument('--wandb_project', type=str, default='owt')
    parser.add_argument('--wandb_run_name', type=str, default='gpt2')
    
    parser.add_argument('--dataset', type=str, default='shakespeare')
    parser.add_argument('--datasets', type=str, nargs='*', default=None)
    parser.add_argument('--dataset_weights', type=float, nargs='*', default=None)
    
    parser.add_argument('--gradient_accumulation_steps', type=int, default=5*8)
    parser.add_argument('--batch_size', type=int, default=12)
    parser.add_argument('--block_size', type=int, default=1024)
    
    parser.add_argument('--n_layer', type=int, default=12)
    parser.add_argument('--n_head', type=int, default=12)
    parser.add_argument('--n_embd', type=int, default=768)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--bias', action='store_true')
    
    parser.add_argument('--learning_rate', type=float, default=6e-4)
    parser.add_argument('--max_iters', type=int, default=600000)
    parser.add_argument('--weight_decay', type=float, default=1e-1)
    parser.add_argument('--beta1', type=float, default=0.9)
    parser.add_argument('--beta2', type=float, default=0.95)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    
    parser.add_argument('--no_decay_lr', action='store_false', dest='decay_lr')
    parser.add_argument('--warmup_iters', type=int, default=2000)
    parser.add_argument('--lr_decay_iters', type=int, default=600000)
    parser.add_argument('--min_lr', type=float, default=6e-5)
    
    parser.add_argument('--backend', type=str, default='nccl')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--dtype', type=str, default='bfloat16', choices=['float32', 'bfloat16', 'float16'])
    parser.add_argument('--no_compile', action='store_false', dest='compile')
    
    parser.add_argument('--no_streaming', action='store_false', dest='use_streaming')
    parser.add_argument('--no_shuffle', action='store_false', dest='shuffle')
    parser.add_argument('--shuffle_buffer_size', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--num_workers', type=int, default=0)
    
    parser.add_argument('--tokenizer', type=str, default='gpt2')
    parser.add_argument('--vocab_path', type=str, default=None)
    parser.add_argument('--merges_path', type=str, default=None)
    
    args = parser.parse_args()
    
    return TrainConfig(
        out_dir=args.out_dir,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        eval_iters=args.eval_iters,
        eval_only=args.eval_only,
        always_save_checkpoint=args.always_save_checkpoint,
        init_from=args.init_from,
        wandb_log=args.wandb_log,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        dataset=args.dataset,
        datasets=args.datasets,
        dataset_weights=args.dataset_weights,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        bias=args.bias,
        learning_rate=args.learning_rate,
        max_iters=args.max_iters,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        decay_lr=args.decay_lr,
        warmup_iters=args.warmup_iters,
        lr_decay_iters=args.lr_decay_iters,
        min_lr=args.min_lr,
        backend=args.backend,
        device=args.device,
        dtype=args.dtype,
        compile=args.compile,
        use_streaming=args.use_streaming,
        shuffle=args.shuffle,
        shuffle_buffer_size=args.shuffle_buffer_size,
        seed=args.seed,
        num_workers=args.num_workers,
        tokenizer=args.tokenizer,
        vocab_path=args.vocab_path,
        merges_path=args.merges_path,
    )


def get_dataset_infos(config: TrainConfig) -> tuple:
    if config.datasets:
        train_datasets = []
        val_datasets = []
        weights = config.dataset_weights or [1.0] * len(config.datasets)
        
        if len(weights) != len(config.datasets):
            weights = [1.0] * len(config.datasets)
        
        for ds_name, weight in zip(config.datasets, weights):
            ds_path = os.path.join('data', ds_name)
            train_datasets.append(DatasetInfo(
                name=ds_name,
                path=ds_path,
                weight=weight,
                split='train'
            ))
            val_datasets.append(DatasetInfo(
                name=ds_name,
                path=ds_path,
                weight=weight,
                split='val'
            ))
        return train_datasets, val_datasets, None, None
    else:
        data_path = os.path.join('data', config.dataset)
        return None, None, data_path, data_path


def main():
    config = parse_args()
    
    ddp = int(os.environ.get('RANK', -1)) != -1
    if ddp:
        init_process_group(backend=config.backend)
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0
        seed_offset = ddp_rank
        assert config.gradient_accumulation_steps % ddp_world_size == 0
        config.gradient_accumulation_steps //= ddp_world_size
    else:
        master_process = True
        seed_offset = 0
        ddp_world_size = 1
        ddp_rank = 0
        device = config.device
    
    tokens_per_iter = config.gradient_accumulation_steps * ddp_world_size * config.batch_size * config.block_size
    print(f"tokens per iteration will be: {tokens_per_iter:,}")
    
    if master_process:
        os.makedirs(config.out_dir, exist_ok=True)
    
    torch.manual_seed(config.seed + seed_offset)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config.dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    
    train_datasets, val_datasets, train_data_path, val_data_path = get_dataset_infos(config)
    
    data_loader_config = DataLoaderConfig(
        block_size=config.block_size,
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        shuffle_buffer_size=config.shuffle_buffer_size,
        seed=config.seed,
        num_workers=config.num_workers,
        pin_memory=(device_type == 'cuda'),
        drop_last=True,
    )
    
    train_loader, val_loader = create_data_loaders(
        config=data_loader_config,
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        train_data_path=train_data_path,
        val_data_path=val_data_path,
        use_streaming=config.use_streaming,
        ddp_rank=ddp_rank,
        ddp_world_size=ddp_world_size,
    )
    
    train_iter = iter(train_loader) if train_loader else None
    val_iter = iter(val_loader) if val_loader else None
    
    data_dir = train_data_path or (train_datasets[0].path if train_datasets else os.path.join('data', config.dataset))
    meta_path = os.path.join(data_dir, 'meta.pkl')
    meta_vocab_size = None
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta.get('vocab_size', None)
        if meta_vocab_size:
            print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")
    
    model_args = dict(
        n_layer=config.n_layer, 
        n_head=config.n_head, 
        n_embd=config.n_embd, 
        block_size=config.block_size,
        bias=config.bias, 
        vocab_size=None, 
        dropout=config.dropout
    )
    
    if config.init_from == 'scratch':
        print("Initializing a new model from scratch")
        if meta_vocab_size is None:
            print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
        model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
    elif config.init_from == 'resume':
        print(f"Resuming training from {config.out_dir}")
        ckpt_path = os.path.join(config.out_dir, 'ckpt.pt')
        checkpoint = torch.load(ckpt_path, map_location=device)
        checkpoint_model_args = checkpoint['model_args']
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = checkpoint_model_args[k]
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint['model']
        unwanted_prefix = '_orig_mod.'
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']
    elif config.init_from.startswith('gpt2'):
        print(f"Initializing from OpenAI GPT-2 weights: {config.init_from}")
        override_args = dict(dropout=config.dropout)
        model = GPT.from_pretrained(config.init_from, override_args)
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = getattr(model.config, k)
    
    if config.block_size < model.config.block_size:
        model.crop_block_size(config.block_size)
        model_args['block_size'] = config.block_size
    
    model.to(device)
    
    scaler = torch.cuda.amp.GradScaler(enabled=(config.dtype == 'float16'))
    
    optimizer = model.configure_optimizers(
        config.weight_decay, 
        config.learning_rate, 
        (config.beta1, config.beta2), 
        device_type
    )
    
    if config.init_from == 'resume':
        optimizer.load_state_dict(checkpoint['optimizer'])
    checkpoint = None
    
    if config.compile:
        print("compiling the model... (takes a ~minute)")
        model = torch.compile(model)
    
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])
    
    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(config.eval_iters)
            loader = train_loader if split == 'train' else val_loader
            if loader is None:
                continue
            
            data_iter = iter(loader)
            for k in range(config.eval_iters):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    batch = next(data_iter)
                
                X = batch['input_ids'].to(device, non_blocking=True)
                Y = batch['labels'].to(device, non_blocking=True)
                
                with ctx:
                    logits, loss = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out
    
    def get_lr(it):
        if it < config.warmup_iters:
            return config.learning_rate * (it + 1) / (config.warmup_iters + 1)
        if it > config.lr_decay_iters:
            return config.min_lr
        decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return config.min_lr + coeff * (config.learning_rate - config.min_lr)
    
    if config.wandb_log and master_process:
        import wandb
        wandb.init(project=config.wandb_project, name=config.wandb_run_name, config=config.__dict__)
    
    if config.init_from == 'resume':
        iter_num = checkpoint.get('iter_num', 0)
        best_val_loss = checkpoint.get('best_val_loss', 1e9)
    else:
        iter_num = 0
        best_val_loss = 1e9
    
    try:
        batch = next(train_iter)
    except StopIteration:
        train_iter = iter(train_loader)
        batch = next(train_iter)
    
    X = batch['input_ids'].to(device, non_blocking=True)
    Y = batch['labels'].to(device, non_blocking=True)
    
    t0 = time.time()
    local_iter_num = 0
    raw_model = model.module if ddp else model
    running_mfu = -1.0
    
    while True:
        lr = get_lr(iter_num) if config.decay_lr else config.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        if iter_num % config.eval_interval == 0 and master_process:
            losses = estimate_loss()
            print(f"step {iter_num}: train loss {losses.get('train', float('nan')):.4f}, val loss {losses.get('val', float('nan')):.4f}")
            if config.wandb_log:
                wandb.log({
                    "iter": iter_num,
                    "train/loss": losses.get('train', float('nan')),
                    "val/loss": losses.get('val', float('nan')),
                    "lr": lr,
                    "mfu": running_mfu * 100,
                })
            if losses.get('val', 1e9) < best_val_loss or config.always_save_checkpoint:
                best_val_loss = losses.get('val', 1e9)
                if iter_num > 0:
                    checkpoint = {
                        'model': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'model_args': model_args,
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                        'config': config.__dict__,
                    }
                    print(f"saving checkpoint to {config.out_dir}")
                    torch.save(checkpoint, os.path.join(config.out_dir, 'ckpt.pt'))
        
        if iter_num == 0 and config.eval_only:
            break
        
        for micro_step in range(config.gradient_accumulation_steps):
            if ddp:
                model.require_backward_grad_sync = (micro_step == config.gradient_accumulation_steps - 1)
            with ctx:
                logits, loss = model(X, Y)
                loss = loss / config.gradient_accumulation_steps
            
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            
            X = batch['input_ids'].to(device, non_blocking=True)
            Y = batch['labels'].to(device, non_blocking=True)
            
            scaler.scale(loss).backward()
        
        if config.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        
        scaler.step(optimizer)
        scaler.update()
        
        optimizer.zero_grad(set_to_none=True)
        
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        
        if iter_num % config.log_interval == 0 and master_process:
            lossf = loss.item() * config.gradient_accumulation_steps
            if local_iter_num >= 5:
                mfu = raw_model.estimate_mfu(config.batch_size * config.gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
        
        iter_num += 1
        local_iter_num += 1
        
        if iter_num > config.max_iters:
            break
    
    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
