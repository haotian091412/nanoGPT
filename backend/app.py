"""
Backend API for decoding strategies visualization
"""
import os
import sys
import pickle
from contextlib import nullcontext

# Add parent directory to path to import model
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import tiktoken
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from model import GPTConfig, GPT

app = Flask(__name__)
CORS(app)

# Model setup
init_from = 'gpt2'
out_dir = 'out'
seed = 1337
device = 'cpu'
dtype = 'float16'
compile = False

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# Load model
print(f"Loading model from {init_from}...")
if init_from == 'resume':
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
elif init_from.startswith('gpt2'):
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))

model.eval()
model.to(device)
if compile:
    model = torch.compile(model)

# Encoder/Decoder setup
load_meta = False
if init_from == 'resume':
    meta_path = os.path.join('data', 'shakespeare_char', 'meta.pkl')
    load_meta = os.path.exists(meta_path)

if load_meta:
    print(f"Loading meta from {meta_path}...")
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])
else:
    print("Using GPT-2 encodings...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)

def generate_with_details(prompt, max_new_tokens, temperature, top_k, top_p, decoding_strategy):
    start_ids = encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    with torch.no_grad():
        with ctx:
            y, details = model.generate(
                x, 
                max_new_tokens, 
                temperature=temperature, 
                top_k=top_k,
                top_p=top_p,
                decoding_strategy=decoding_strategy,
                return_details=True
            )
    
    # Add token text to details
    for step in details:
        step['selected_token_text'] = decode([step['selected_token_id']])
        for tok in step['top_tokens']:
            tok['token_text'] = decode([tok['token_id']])
    
    # Get full generated text
    generated_tokens = y[0].tolist()
    prompt_tokens = start_ids
    new_tokens = generated_tokens[len(prompt_tokens):]
    
    return {
        'prompt': prompt,
        'prompt_tokens': prompt_tokens,
        'generated_text': decode(new_tokens),
        'generated_tokens': new_tokens,
        'full_text': decode(generated_tokens),
        'full_tokens': generated_tokens,
        'details': details,
        'config': {
            'temperature': temperature,
            'top_k': top_k,
            'top_p': top_p,
            'decoding_strategy': decoding_strategy,
            'max_new_tokens': max_new_tokens
        }
    }

@app.route('/api/generate', methods=['POST'])
def api_generate():
    data = request.json
    prompt = data.get('prompt', '\n')
    max_new_tokens = data.get('max_new_tokens', 50)
    temperature = data.get('temperature', 0.8)
    top_k = data.get('top_k', 40)
    top_p = data.get('top_p', 0.9)
    decoding_strategy = data.get('decoding_strategy', 'top_k')
    
    try:
        result = generate_with_details(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            decoding_strategy=decoding_strategy
        )
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/compare', methods=['POST'])
def api_compare():
    data = request.json
    prompt = data.get('prompt', '\n')
    max_new_tokens = data.get('max_new_tokens', 50)
    
    strategies = [
        {'name': 'greedy', 'label': 'Greedy', 'config': {'decoding_strategy': 'greedy', 'top_k': None, 'top_p': None}},
        {'name': 'top_k', 'label': 'Top-K', 'config': {'decoding_strategy': 'top_k', 'top_k': data.get('top_k', 40), 'top_p': None}},
        {'name': 'top_p', 'label': 'Top-P', 'config': {'decoding_strategy': 'top_p', 'top_k': None, 'top_p': data.get('top_p', 0.9)}}
    ]
    
    temperature = data.get('temperature', 0.8)
    
    results = {}
    for strat in strategies:
        try:
            result = generate_with_details(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=strat['config']['top_k'],
                top_p=strat['config']['top_p'],
                decoding_strategy=strat['config']['decoding_strategy']
            )
            results[strat['name']] = {
                'label': strat['label'],
                'result': result
            }
        except Exception as e:
            results[strat['name']] = {
                'label': strat['label'],
                'error': str(e)
            }
    
    return jsonify(results)

@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('frontend', path)

if __name__ == '__main__':
    print("Starting server on http://localhost:9001")
    app.run(host='0.0.0.0', port=9001, debug=True, use_reloader=False)
