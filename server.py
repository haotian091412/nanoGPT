"""
Streaming GPT visualization server with SSE
"""
import os
import json
import pickle
import torch
from contextlib import nullcontext
from flask import Flask, Response, request, render_template_string
from model import GPTConfig, GPT
import tiktoken

app = Flask(__name__)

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
        device = 'mps'
        dtype = 'float32'
    else:
        device = 'cpu'
        dtype = 'float32'
    
    torch.manual_seed(seed)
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
    
    print(f"Model loaded on {device}")

@app.route('/')
def index():
    html = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GPT Token Generation Visualizer</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #e0e0e0;
            padding: 20px;
        }
        
        .container {
            max-width: 1600px;
            margin: 0 auto;
        }
        
        h1 {
            text-align: center;
            margin-bottom: 30px;
            color: #64ffda;
            font-size: 2em;
        }
        
        .controls {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 24px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .control-group {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            align-items: flex-end;
        }
        
        .control-item {
            flex: 1;
            min-width: 200px;
        }
        
        .control-item label {
            display: block;
            margin-bottom: 8px;
            color: #90caf9;
            font-weight: 500;
        }
        
        .control-item input[type="text"],
        .control-item input[type="number"] {
            width: 100%;
            padding: 12px 16px;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 8px;
            color: #fff;
            font-size: 14px;
            transition: border-color 0.3s;
        }
        
        .control-item input[type="text"]:focus,
        .control-item input[type="number"]:focus {
            outline: none;
            border-color: #64ffda;
        }
        
        .slider-container {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        
        .slider-container input[type="range"] {
            flex: 1;
            -webkit-appearance: none;
            height: 6px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 3px;
            outline: none;
        }
        
        .slider-container input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 18px;
            height: 18px;
            background: #64ffda;
            border-radius: 50%;
            cursor: pointer;
        }
        
        .slider-value {
            min-width: 50px;
            text-align: center;
            background: rgba(100, 255, 218, 0.1);
            padding: 4px 8px;
            border-radius: 4px;
            color: #64ffda;
            font-weight: 600;
        }
        
        .btn {
            padding: 12px 32px;
            background: linear-gradient(135deg, #64ffda 0%, #00b8d4 100%);
            border: none;
            border-radius: 8px;
            color: #1a1a2e;
            font-weight: 600;
            font-size: 15px;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(100, 255, 218, 0.3);
        }
        
        .btn:disabled {
            background: #444;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        
        .btn-stop {
            background: linear-gradient(135deg, #ff6b6b 0%, #ee5a5a 100%);
        }
        
        .main-content {
            display: grid;
            grid-template-columns: 1fr 350px;
            gap: 24px;
        }
        
        @media (max-width: 1000px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
        
        .text-panel {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 24px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .text-panel h2 {
            margin-bottom: 16px;
            color: #90caf9;
            font-size: 1.2em;
        }
        
        .generated-text {
            min-height: 300px;
            max-height: 500px;
            overflow-y: auto;
            font-family: 'Monaco', 'Menlo', monospace;
            font-size: 16px;
            line-height: 1.8;
            white-space: pre-wrap;
            word-break: break-word;
        }
        
        .token {
            display: inline-block;
            transition: background-color 0.3s;
            padding: 2px 0;
            margin: -2px 0;
        }
        
        .token.current {
            background: linear-gradient(120deg, rgba(100, 255, 218, 0.3), rgba(0, 184, 212, 0.3));
            border-radius: 4px;
            animation: pulse 0.5s ease-in-out;
        }
        
        .token.highlighted {
            background: linear-gradient(120deg, rgba(255, 107, 107, 0.2), rgba(255, 159, 67, 0.2));
            border-radius: 4px;
        }
        
        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.02); }
        }
        
        .topk-panel {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 16px;
            padding: 24px;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .topk-panel h2 {
            margin-bottom: 16px;
            color: #90caf9;
            font-size: 1.2em;
        }
        
        .candidate-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        
        .candidate {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 10px 12px;
            background: rgba(255, 255, 255, 0.03);
            border-radius: 8px;
            transition: background 0.2s;
        }
        
        .candidate:hover {
            background: rgba(255, 255, 255, 0.08);
        }
        
        .candidate.selected {
            background: rgba(100, 255, 218, 0.15);
            border: 1px solid rgba(100, 255, 218, 0.5);
        }
        
        .candidate-rank {
            width: 24px;
            text-align: center;
            font-weight: 600;
            color: #888;
            font-size: 12px;
        }
        
        .candidate-token {
            flex: 1;
            font-family: 'Monaco', 'Menlo', monospace;
            font-size: 15px;
            color: #fff;
        }
        
        .candidate-token::before {
            content: '\"';
            color: #888;
        }
        
        .candidate-token::after {
            content: '\"';
            color: #888;
        }
        
        .prob-bar-container {
            width: 120px;
            height: 8px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 4px;
            overflow: hidden;
        }
        
        .prob-bar {
            height: 100%;
            background: linear-gradient(90deg, #64ffda, #00b8d4);
            border-radius: 4px;
            transition: width 0.3s ease;
        }
        
        .candidate.selected .prob-bar {
            background: linear-gradient(90deg, #ff6b6b, #ff9f43);
        }
        
        .prob-value {
            min-width: 55px;
            text-align: right;
            font-size: 13px;
            color: #b0b0b0;
        }
        
        .status-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
        }
        
        .status {
            color: #90caf9;
            font-size: 14px;
        }
        
        .step-info {
            color: #888;
            font-size: 13px;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: #64ffda;
        }
        
        .spinner {
            width: 40px;
            height: 40px;
            border: 3px solid rgba(100, 255, 218, 0.1);
            border-top-color: #64ffda;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 16px;
        }
        
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>GPT Token Generation Visualizer</h1>
        
        <div class="controls">
            <div class="control-group">
                <div class="control-item" style="flex: 2; min-width: 300px;">
                    <label>Prompt (开始文本)</label>
                    <input type="text" id="prompt" value="In a shocking finding, scientists discovered a herd of unicorns living in a remote, previously unexplored valley, in the Andes Mountains. Even more surprising to the researchers was the fact that the unicorns spoke perfect English." placeholder="输入开始文本...">
                </div>
                <div class="control-item">
                    <label>Max Tokens</label>
                    <input type="number" id="maxTokens" value="100" min="1" max="500">
                </div>
                <div class="control-item">
                    <label>Temperature: <span class="slider-value" id="tempValue">0.8</span></label>
                    <div class="slider-container">
                        <input type="range" id="temperature" min="0" max="2" step="0.1" value="0.8">
                        <span class="slider-value" id="tempDisplay">0.8</span>
                    </div>
                </div>
                <div class="control-item">
                    <label>Top-K: <span class="slider-value" id="topkValue">10</span></label>
                    <div class="slider-container">
                        <input type="range" id="topk" min="1" max="50" step="1" value="10">
                        <span class="slider-value" id="topkDisplay">10</span>
                    </div>
                </div>
                <div class="control-item">
                    <button class="btn" id="generateBtn">Generate</button>
                    <button class="btn btn-stop" id="stopBtn" style="display: none;">Stop</button>
                </div>
            </div>
        </div>
        
        <div class="main-content">
            <div class="text-panel">
                <h2>Generated Text</h2>
                <div class="generated-text" id="generatedText">
                    <div class="loading" id="loading" style="display: none;">
                        <div class="spinner"></div>
                        <p>Generating...</p>
                    </div>
                </div>
                <div class="status-bar">
                    <span class="status" id="status">Ready</span>
                    <span class="step-info" id="stepInfo"></span>
                </div>
            </div>
            
            <div class="topk-panel">
                <h2>Top-K Candidates (每步)</h2>
                <div class="candidate-list" id="candidateList">
                    <div style="color: #666; text-align: center; padding: 40px;">
                        开始生成后显示候选 token
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let eventSource = null;
        let isGenerating = false;
        let allTokens = [];
        
        const tempSlider = document.getElementById('temperature');
        const tempDisplay = document.getElementById('tempDisplay');
        const tempValue = document.getElementById('tempValue');
        const topkSlider = document.getElementById('topk');
        const topkDisplay = document.getElementById('topkDisplay');
        const topkValue = document.getElementById('topkValue');
        const generateBtn = document.getElementById('generateBtn');
        const stopBtn = document.getElementById('stopBtn');
        const generatedText = document.getElementById('generatedText');
        const candidateList = document.getElementById('candidateList');
        const statusEl = document.getElementById('status');
        const stepInfo = document.getElementById('stepInfo');
        const loading = document.getElementById('loading');
        
        tempSlider.addEventListener('input', (e) => {
            tempDisplay.textContent = e.target.value;
            tempValue.textContent = e.target.value;
        });
        
        topkSlider.addEventListener('input', (e) => {
            topkDisplay.textContent = e.target.value;
            topkValue.textContent = e.target.value;
        });
        
        generateBtn.addEventListener('click', startGeneration);
        stopBtn.addEventListener('click', stopGeneration);
        
        function startGeneration() {
            if (isGenerating) return;
            
            const prompt = document.getElementById('prompt').value;
            const maxTokens = parseInt(document.getElementById('maxTokens').value);
            const temperature = parseFloat(tempSlider.value);
            const top_k = parseInt(topkSlider.value);
            
            if (!prompt.trim()) {
                alert('请输入开始文本');
                return;
            }
            
            isGenerating = true;
            allTokens = [];
            generateBtn.disabled = true;
            stopBtn.style.display = 'inline-block';
            statusEl.textContent = 'Generating...';
            statusEl.style.color = '#64ffda';
            generatedText.innerHTML = '';
            loading.style.display = 'block';
            candidateList.innerHTML = '<div style="color: #666; text-align: center; padding: 40px;">等待第一步...</div>';
            
            const url = `/generate?prompt=${encodeURIComponent(prompt)}&max_tokens=${maxTokens}&temperature=${temperature}&top_k=${top_k}`;
            
            eventSource = new EventSource(url);
            
            eventSource.onmessage = function(event) {
                loading.style.display = 'none';
                const data = JSON.parse(event.data);
                
                if (data.done) {
                    finishGeneration();
                    return;
                }
                
                updateUI(data);
            };
            
            eventSource.onerror = function(error) {
                console.error('SSE error:', error);
                if (isGenerating) {
                    finishGeneration();
                }
            };
        }
        
        function stopGeneration() {
            if (eventSource) {
                eventSource.close();
                eventSource = null;
            }
            finishGeneration();
        }
        
        function finishGeneration() {
            isGenerating = false;
            generateBtn.disabled = false;
            stopBtn.style.display = 'none';
            statusEl.textContent = 'Done';
            statusEl.style.color = '#64ffda';
            
            const currentToken = document.querySelector('.token.current');
            if (currentToken) {
                currentToken.classList.remove('current');
            }
        }
        
        function updateUI(data) {
            stepInfo.textContent = `Step: ${data.step + 1}`;
            
            updateCandidates(data);
            addToken(data);
        }
        
        function updateCandidates(data) {
            const maxProb = Math.max(...data.top_k_probs);
            const selectedTokenId = data.token_id;
            
            let html = '';
            data.top_k_tokens.forEach((tokenId, index) => {
                const token = data.token_texts ? data.token_texts[index] : `[${tokenId}]`;
                const prob = data.top_k_probs[index];
                const logit = data.top_k_logits[index];
                const isSelected = tokenId === selectedTokenId;
                const barWidth = (prob / maxProb) * 100;
                const probPercent = (prob * 100).toFixed(2);
                
                html += `
                    <div class="candidate ${isSelected ? 'selected' : ''}">
                        <span class="candidate-rank">${index + 1}</span>
                        <span class="candidate-token">${escapeHtml(token)}</span>
                        <div class="prob-bar-container">
                            <div class="prob-bar" style="width: ${barWidth}%"></div>
                        </div>
                        <span class="prob-value">${probPercent}%</span>
                    </div>
                `;
            });
            
            candidateList.innerHTML = html;
        }
        
        function addToken(data) {
            const prevCurrent = document.querySelector('.token.current');
            if (prevCurrent) {
                prevCurrent.classList.remove('current');
                prevCurrent.classList.add('highlighted');
            }
            
            const tokenText = data.generated_text || `[${data.token_id}]`;
            
            const tokenSpan = document.createElement('span');
            tokenSpan.className = 'token current';
            tokenSpan.textContent = tokenText;
            tokenSpan.dataset.step = data.step;
            tokenSpan.dataset.tokenId = data.token_id;
            
            generatedText.appendChild(tokenSpan);
            allTokens.push({
                step: data.step,
                tokenId: data.token_id,
                text: tokenText
            });
            
            generatedText.scrollTop = generatedText.scrollHeight;
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""
    return render_template_string(html)

@app.route('/generate')
def generate():
    prompt = request.args.get('prompt', '')
    max_tokens = int(request.args.get('max_tokens', 100))
    temperature = float(request.args.get('temperature', 0.8))
    top_k = int(request.args.get('top_k', 10))
    
    def generate_stream():
        start_ids = encode(prompt)
        x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
        
        with torch.no_grad():
            with ctx:
                for step_data in model.generate_stream(x, max_tokens, temperature=temperature, top_k=top_k):
                    if step_data.get('done', False):
                        final_text = decode(step_data['sequence'])
                        yield f"data: {json.dumps({'done': True, 'full_text': final_text})}\n\n"
                        break
                    
                    token_id = step_data['token_id']
                    top_k_token_ids = step_data['top_k_tokens']
                    top_k_probs = step_data['top_k_probs']
                    top_k_logits = step_data['top_k_logits']
                    sequence = step_data['sequence']
                    
                    top_k_token_texts = [decode([tid]) for tid in top_k_token_ids]
                    generated_text = decode([token_id])
                    
                    response = {
                        'step': step_data['step'],
                        'token_id': token_id,
                        'generated_text': generated_text,
                        'top_k_tokens': top_k_token_ids,
                        'top_k_token_texts': top_k_token_texts,
                        'top_k_probs': top_k_probs,
                        'top_k_logits': top_k_logits,
                        'sequence': sequence,
                    }
                    
                    yield f"data: {json.dumps(response)}\n\n"
    
    return Response(generate_stream(), mimetype='text/event-stream')

if __name__ == '__main__':
    print("Initializing model...")
    init_model()
    print("\nStarting server at http://localhost:5001")
    app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)
