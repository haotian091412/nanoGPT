"""
Streaming GPT visualization server with SSE
Fixed version with proper streaming
"""
import sys
import json
import torch
from contextlib import nullcontext
from flask import Flask, Response, request, render_template
from flask_cors import CORS
from model import GPTConfig, GPT
import tiktoken

app = Flask(__name__)
CORS(app)

model = None
encode = None
decode = None
device = None
ctx = None

def init_model():
    global model, encode, decode, device, ctx
    
    init_from = 'gpt2'
    seed = 1337
    
    if torch.cuda.is_available():
        device = 'cuda'
        dtype = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("MPS available, but falling back to CPU for stability...")
        device = 'cpu'
        dtype = 'float32'
    else:
        device = 'cpu'
        dtype = 'float32'
    
    print(f"Using device: {device}")
    
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    
    print(f"Loading model from {init_from}...")
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))
    model.eval()
    model.to(device)
    
    print("Loading tiktoken encoder...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)
    
    print(f"Model loaded successfully!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/test')
def test_page():
    return render_template('test.html')

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

def generate_inner(prompt, max_tokens, temperature, top_k):
    print(f"\n[GENERATE] Starting generation...")
    print(f"  prompt: {prompt[:50]}...")
    print(f"  max_tokens: {max_tokens}, temperature: {temperature}, top_k: {top_k}")
    sys.stdout.flush()
    
    init_msg = f"data: {json.dumps({'status': 'connected', 'prompt': prompt})}\n\n"
    yield init_msg.encode('utf-8')
    sys.stdout.flush()
    print("  [INIT] Sent initial connected message")
    
    try:
        start_ids = encode(prompt)
        print(f"  Encoded to {len(start_ids)} tokens")
        sys.stdout.flush()
        
        x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
        
        with torch.no_grad():
            with ctx:
                step_count = 0
                for step_data in model.generate_stream(x, max_tokens, temperature=temperature, top_k=top_k):
                    step_count += 1
                    
                    if step_data.get('done', False):
                        print(f"  [DONE] Generation complete. Total steps: {step_count}")
                        sys.stdout.flush()
                        msg = f"data: {json.dumps({'done': True})}\n\n"
                        yield msg.encode('utf-8')
                        break
                    
                    token_id = step_data['token_id']
                    top_k_token_ids = step_data['top_k_tokens']
                    top_k_probs = step_data['top_k_probs']
                    top_k_logits = step_data['top_k_logits']
                    
                    top_k_token_texts = [decode([tid]) for tid in top_k_token_ids]
                    generated_text = decode([token_id])
                    
                    print(f"  [Step {step_data['step']}] Generated token: {token_id} -> '{generated_text}', top_prob={top_k_probs[0]:.3f}")
                    sys.stdout.flush()
                    
                    response = {
                        'step': step_data['step'],
                        'token_id': token_id,
                        'generated_text': generated_text,
                        'top_k_tokens': top_k_token_ids,
                        'token_texts': top_k_token_texts,
                        'top_k_probs': top_k_probs,
                        'top_k_logits': top_k_logits,
                    }
                    
                    json_str = json.dumps(response, ensure_ascii=False)
                    full_message = f"data: {json_str}\n\n"
                    
                    yield full_message.encode('utf-8')
                    
    except Exception as e:
        print(f"  [ERROR] in generate_inner: {e}")
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        error_msg = f"data: {json.dumps({'error': str(e)})}\n\n"
        yield error_msg.encode('utf-8')

@app.route('/generate')
def generate():
    try:
        prompt = request.args.get('prompt', '')
        max_tokens = int(request.args.get('max_tokens', 15))
        temperature = float(request.args.get('temperature', 0.8))
        top_k = int(request.args.get('top_k', 5))
        
        print(f"\n=== /generate endpoint called ===")
        print(f"Prompt: {prompt[:50]}...")
        print(f"Params: max_tokens={max_tokens}, temperature={temperature}, top_k={top_k}")
        sys.stdout.flush()
        
        def stream():
            for message in generate_inner(prompt, max_tokens, temperature, top_k):
                yield message
        
        response = Response(
            stream(),
            mimetype='text/event-stream',
        )
        response.headers['Cache-Control'] = 'no-cache'
        response.headers['X-Accel-Buffering'] = 'no'
        response.headers['Connection'] = 'keep-alive'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        
        print("Returning streaming response")
        sys.stdout.flush()
        return response
        
    except Exception as e:
        print(f"[ERROR] in /generate endpoint: {e}")
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        return Response(
            f"data: {json.dumps({'error': str(e)})}\n\n",
            mimetype='text/event-stream'
        )

if __name__ == '__main__':
    print("=" * 60)
    print("GPT Token Visualization Server")
    print("=" * 60)
    print("\nInitializing model...")
    init_model()
    print("\n" + "=" * 60)
    print("Server starting at http://localhost:8080")
    print("=" * 60)
    sys.stdout.flush()
    app.run(host='127.0.0.1', port=8080, debug=False, threaded=True)
