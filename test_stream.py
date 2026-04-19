"""
Quick test to verify generate_stream works
"""
import torch
from model import GPT

print("Testing generate_stream...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

try:
    print("\nLoading GPT2...")
    model = GPT.from_pretrained('gpt2', dict(dropout=0.0))
    model.eval()
    
    print(f"Model loaded. Number of params: {model.get_num_params()/1e6:.2f}M")
    
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)
    
    prompt = "Hello"
    start_ids = encode(prompt)
    print(f"\nEncoded prompt '{prompt}': {start_ids}")
    
    x = torch.tensor(start_ids, dtype=torch.long)[None, ...]
    print(f"Input tensor shape: {x.shape}")
    
    print("\n=== Testing generate_stream (3 steps) ===")
    
    step_count = 0
    with torch.no_grad():
        for step_data in model.generate_stream(x, 3, temperature=0.8, top_k=10):
            print(f"\nStep {step_data.get('step', 'N/A')}:")
            if step_data.get('done'):
                print("  Done!")
                print(f"  Final sequence length: {len(step_data['sequence'])}")
            else:
                token_id = step_data['token_id']
                token_text = decode([token_id])
                print(f"  Generated token: {token_id} -> '{token_text}'")
                print(f"  Top-K candidates: {len(step_data['top_k_tokens'])} tokens")
                print(f"  Top probs: {[f'{p:.3f}' for p in step_data['top_k_probs'][:5]]}")
            
            step_count += 1
            if step_count > 5:
                print("Breaking early...")
                break
    
    print("\n=== SUCCESS: generate_stream works! ===")
    
except Exception as e:
    print(f"\n=== ERROR ===")
    import traceback
    traceback.print_exc()
