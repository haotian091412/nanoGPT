"""
Sample from a trained model with real-time monitoring.
"""
import os
import pickle
import json
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT
from generation_monitor import GenerationMonitor

# -----------------------------------------------------------------------------
init_from = 'resume' # either 'resume' (from an out_dir) or a gpt2 variant (e.g. 'gpt2-xl')
out_dir = 'out' # ignored if init_from is not 'resume'
start = "\n" # or "<|endoftext|>" or etc. Can also specify a file, use as: "FILE:prompt.txt"
num_samples = 1 # number of samples to draw
max_new_tokens = 500 # number of tokens generated in each sample
temperature = 0.8 # 1.0 = no change, < 1.0 = less random, > 1.0 = more random, in predictions
top_k = 200 # retain only the top_k most likely tokens, clamp others to have 0 probability
seed = 1337
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', etc.
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32' or 'bfloat16' or 'float16'
compile = False # use PyTorch 2.0 to compile the model to be faster

# Monitoring configuration
ngram_size = 4
repetition_threshold = 3
entropy_window_size = 10
entropy_drop_threshold = 0.5
min_entropy_threshold = 1.0
output_json = "monitoring_output.json"

exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# model
if init_from == 'resume':
    # init from a model saved in a specific directory
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    # init from a given GPT-2 model
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

model.eval()
model.to(device)
if compile:
    model = torch.compile(model) # requires PyTorch 2.0 (optional)

# look for the meta pickle in case it is available in the dataset folder
load_meta = False
if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']: # older checkpoints might not have these...
    meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
    load_meta = os.path.exists(meta_path)
if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    # TODO want to make this more general to arbitrary encoder/decoder schemes
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    # ok let's assume gpt-2 encodings by default
    print("No meta.pkl found, assuming GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

# encode the beginning of the prompt
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start)
x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

# run generation with monitoring
print("=" * 60)
print("Generating with real-time monitoring...")
print("=" * 60)

monitor = GenerationMonitor(
    ngram_size=ngram_size,
    repetition_threshold=repetition_threshold,
    entropy_window_size=entropy_window_size,
    entropy_drop_threshold=entropy_drop_threshold,
    min_entropy_threshold=min_entropy_threshold,
)

all_monitoring_data = []

with torch.no_grad():
    with ctx:
        for k in range(num_samples):
            print(f"\n--- Sample {k+1}/{num_samples} ---")
            
            monitor = GenerationMonitor(
                ngram_size=ngram_size,
                repetition_threshold=repetition_threshold,
                entropy_window_size=entropy_window_size,
                entropy_drop_threshold=entropy_drop_threshold,
                min_entropy_threshold=min_entropy_threshold,
            )
            
            def step_callback(step_info):
                step = step_info['step']
                is_anomaly = step_info['is_anomaly']
                entropy = step_info['entropy']
                
                status = "⚠️  " if is_anomaly else "   "
                print(f"{status}Step {step:4d} | Entropy: {entropy:.3f} | "
                      f"Repeat: {step_info['is_consecutive_repeat']} | "
                      f"Anomaly: {step_info['is_entropy_anomaly']}")
                if is_anomaly and step_info.get('anomaly_reason'):
                    print(f"      Reason: {step_info['anomaly_reason']}")
            
            y, history = model.generate_with_monitoring(
                x, 
                max_new_tokens, 
                temperature=temperature, 
                top_k=top_k,
                monitor=monitor,
                decode_func=decode,
                step_callback=step_callback,
            )
            
            generated_text = decode(y[0].tolist())
            print(f"\nGenerated text:")
            print(generated_text)
            print('---------------')
            
            summary = monitor.get_summary()
            print(f"\nSummary for sample {k+1}:")
            print(json.dumps(summary, indent=2))
            
            all_monitoring_data.append({
                "sample_index": k,
                "generated_text": generated_text,
                "monitoring_history": monitor.history,
                "summary": summary,
                "config": {
                    "ngram_size": ngram_size,
                    "repetition_threshold": repetition_threshold,
                    "entropy_window_size": entropy_window_size,
                    "entropy_drop_threshold": entropy_drop_threshold,
                    "min_entropy_threshold": min_entropy_threshold,
                }
            })

if output_json:
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump({
            "samples": all_monitoring_data,
            "global_config": {
                "temperature": temperature,
                "top_k": top_k,
                "max_new_tokens": max_new_tokens,
            }
        }, f, indent=2, ensure_ascii=False)
    print(f"\nMonitoring data saved to: {output_json}")
