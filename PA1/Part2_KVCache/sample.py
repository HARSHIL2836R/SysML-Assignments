"""
Sample from a trained model with KV Cache support.
This script demonstrates the speed improvement from using KV caching during generation.
"""
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT
import time

# Settings
init_from = 'gpt2'  # 'resume' or 'gpt2' variant
start = "\n"  # Prompt to start generation
num_samples = 3  # Number of samples to generate
max_new_tokens = 100  # Tokens to generate
temperature = 0.8  # Sampling temperature
top_k = 200  # Top-k sampling
seed = 1337
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'
compile = False  # Use PyTorch 2.0 compilation

# Setup
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# Model loading
if init_from.startswith('gpt2'):
    print(f"Loading pre-trained {init_from} model...")
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))
else:
    raise ValueError(f"init_from '{init_from}' not yet supported")

model.eval()
model.to(device)
if compile:
    model = torch.compile(model)

# Tokenizer setup
print("Loading GPT-2 tokenizer...")
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)

# Encode the beginning of the prompt
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start)
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]

# Generation with and without KV cache - comparison
print("\n" + "="*70)
print("GENERATION COMPARISON: With vs Without KV Cache")
print("="*70)

print(f"\nGenerating {max_new_tokens} tokens with {num_samples} samples...")
print(f"Device: {device_type.upper()}")

# Test 1: Without KV Cache (baseline)
print("\n--- Baseline: Without KV Cache ---")
with torch.no_grad():
    with ctx:
        torch.cuda.synchronize() if device_type == 'cuda' else None
        start_time = time.time()
        
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, use_kv_cache=False)
            output = decode(y[0].tolist())
            print(f"\nSample {k+1}:\n{output}")
        
        torch.cuda.synchronize() if device_type == 'cuda' else None
        end_time = time.time()

time_without_cache = end_time - start_time
tokens_per_second_without = (num_samples * max_new_tokens) / time_without_cache

print(f"\n{'='*70}")
print(f"Total time (no cache): {time_without_cache:.4f}s")
print(f"Throughput: {tokens_per_second_without:.2f} tokens/second")

# Test 2: With KV Cache (optimized)
print("\n--- Optimized: With KV Cache ---")
with torch.no_grad():
    with ctx:
        torch.cuda.synchronize() if device_type == 'cuda' else None
        start_time = time.time()
        
        for k in range(num_samples):
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, use_kv_cache=True)
            output = decode(y[0].tolist())
            print(f"\nSample {k+1}:\n{output}")
        
        torch.cuda.synchronize() if device_type == 'cuda' else None
        end_time = time.time()

time_with_cache = end_time - start_time
tokens_per_second_with = (num_samples * max_new_tokens) / time_with_cache

print(f"\nTotal time (with cache): {time_with_cache:.4f}s")
print(f"Throughput: {tokens_per_second_with:.2f} tokens/second")

# Speedup calculation
speedup = time_without_cache / time_with_cache
print(f"\n{'='*70}")
print(f"SPEEDUP: {speedup:.2f}x faster with KV Cache")
print(f"Time saved: {time_without_cache - time_with_cache:.4f}s ({(1 - 1/speedup)*100:.1f}% reduction)")
print("="*70)

# Single sample output for verification
print("\n" + "="*70)
print("FINAL SAMPLE OUTPUT (using KV Cache)")
print("="*70)
with torch.no_grad():
    with ctx:
        y_final = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, use_kv_cache=True)
        output_final = decode(y_final[0].tolist())
        print(output_final)
