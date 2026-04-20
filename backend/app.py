"""
Backend API for GPT generation visualization
"""
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import GPTConfig, GPT

app = Flask(__name__)
CORS(app)

# -----------------------------------------------------------------------------
# Model configuration
init_from = 'gpt2'  # either 'resume' (from an out_dir) or a gpt2 variant (e.g. 'gpt2-xl')
out_dir = 'out'  # ignored if init_from is not 'resume'
seed = 1337
device = 'cpu'  # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', etc.
dtype = 'float32'
compile = False
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# Global model and tokenizer
model = None
enc = None
encode = None
decode = None

def load_model():
    global model, enc, encode, decode
    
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
    
    # Load tokenizer
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)
    
    print(f"Model loaded: {init_from}")
    print(f"Device: {device}")

@app.route('/api/generate', methods=['POST'])
def generate():
    data = request.json
    prompt = data.get('prompt', '\n')
    max_new_tokens = data.get('max_new_tokens', 50)
    temperature = data.get('temperature', 1.0)
    top_k = data.get('top_k', 200)
    return_top_k = data.get('return_top_k', 10)
    
    # Encode prompt
    start_ids = encode(prompt)
    initial_length = len(start_ids)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    # Generate with details
    with torch.no_grad():
        with ctx:
            y, details = model.generate_with_details(
                x,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                return_top_k=return_top_k
            )
    
    # Convert token IDs to text and enrich details
    full_tokens = y[0].tolist()
    result = {
        'prompt': prompt,
        'initial_tokens': initial_length,
        'max_new_tokens': max_new_tokens,
        'temperature': temperature,
        'top_k': top_k,
        'return_top_k': return_top_k,
        'full_text': decode(full_tokens),
        'full_tokens': full_tokens,
        'steps': []
    }
    
    for i, step_info in enumerate(details):
        # Get tokens up to this step (including the selected token)
        tokens_up_to_step = full_tokens[:initial_length + i + 1]
        text_up_to_step = decode(tokens_up_to_step)
        
        # Decode top-k tokens
        top_k_token_texts = []
        for token_id in step_info['top_k_tokens']:
            try:
                token_text = decode([token_id])
            except:
                token_text = f"<{token_id}>"
            top_k_token_texts.append(token_text)
        
        # Decode selected token
        try:
            selected_token_text = decode([step_info['selected_token']])
        except:
            selected_token_text = f"<{step_info['selected_token']}>"
        
        enriched_step = {
            'step': step_info['step'],
            'current_text': text_up_to_step,
            'current_tokens': tokens_up_to_step,
            'top_k_tokens': step_info['top_k_tokens'],
            'top_k_token_texts': top_k_token_texts,
            'top_k_probabilities': step_info['top_k_probabilities'],
            'selected_token': step_info['selected_token'],
            'selected_token_text': selected_token_text,
            'selected_probability': step_info['selected_probability']
        }
        result['steps'].append(enriched_step)
    
    return jsonify(result)

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': init_from, 'device': device})

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory('static', path)

if __name__ == '__main__':
    print("Loading model...")
    load_model()
    print("Starting server on http://localhost:9002")
    app.run(host='0.0.0.0', port=9002, debug=True)
