"""
Sample from a trained model with profiling for inference time and memory usage.
This script measures:
1. Total inference time and per-token time as a function of input prompt size
2. Total inference time and per-token time as a function of output size
3. Memory usage changes during inference
"""
import os
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT
import time
import matplotlib.pyplot as plt
import psutil
import numpy as np

# Device and settings
device = 'cuda' if torch.cuda.is_available() else 'cpu'
device_type = 'cuda' if 'cuda' in device else 'cpu'

# Memory profiling utilities
class MemoryTracker:
    def __init__(self, device='cuda'):
        self.device = device
        self.peak_memory = 0
        self.memory_snapshots = []
    
    def get_memory_usage(self):
        """Get current memory usage in MB"""
        if self.device == 'cuda':
            torch.cuda.synchronize()
            return torch.cuda.memory_allocated() / 1024 / 1024
        else:
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / 1024 / 1024
    
    def reset(self):
        """Reset memory tracking"""
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        self.peak_memory = 0
        self.memory_snapshots = []
    
    def track(self):
        """Track current memory usage"""
        mem = self.get_memory_usage()
        self.memory_snapshots.append(mem)
        if mem > self.peak_memory:
            self.peak_memory = mem
        return mem

def load_model(init_from='gpt2', device='cuda', dtype='float16'):
    """Load the GPT model"""
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
    
    if init_from.startswith('gpt2'):
        print(f"Loading pretrained {init_from} model...")
        model = GPT.from_pretrained(init_from, dict(dropout=0.0))
    
    model.eval()
    model.to(device)
    return model, ctx

def setup_tokenizer():
    """Setup tokenizer"""
    print("Loading GPT-2 tokenizer...")
    enc = tiktoken.get_encoding("gpt2")
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)
    return encode, decode

def profile_inference_vs_input_size(model, encode, decode, ctx, device):
    """Profile inference time vs input prompt size"""
    print("\n" + "="*60)
    print("PROFILING: Inference Time vs Input Prompt Size")
    print("="*60)
    
    # Sample texts of varying lengths
    short_text = "The quick brown fox"
    medium_text = "The quick brown fox jumps over the lazy dog. " * 3
    long_text = "The quick brown fox jumps over the lazy dog. " * 10
    very_long_text = "The quick brown fox jumps over the lazy dog. " * 30
    
    test_prompts = [
        ("Very Short (5 tokens)", short_text),
        ("Short (30 tokens)", medium_text),
        ("Medium (70 tokens)", long_text),
        ("Long (200 tokens)", very_long_text),
    ]
    
    results = []
    max_new_tokens = 50  # Fixed output size for this test
    
    for label, prompt_text in test_prompts:
        prompt_ids = encode(prompt_text)
        prompt_length = len(prompt_ids)
        
        if prompt_length > 950:  # Leave some room for generation
            prompt_ids = prompt_ids[:950]
            prompt_length = len(prompt_ids)
        
        x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, ...]
        
        # Warmup
        with torch.no_grad():
            with ctx:
                _ = model.generate(x, 5, temperature=0.8, top_k=200)
        
        # Measure
        torch.cuda.synchronize() if device == 'cuda' else None
        start_time = time.time()
        
        memory_tracker = MemoryTracker(device)
        memory_tracker.reset()
        memory_tracker.track()
        
        with torch.no_grad():
            with ctx:
                y = model.generate(x, max_new_tokens, temperature=0.8, top_k=200)
        
        memory_tracker.track()
        torch.cuda.synchronize() if device == 'cuda' else None
        end_time = time.time()
        
        total_time = end_time - start_time
        per_token_time = total_time / max_new_tokens
        peak_memory = memory_tracker.peak_memory
        
        output_length = y.shape[1] - prompt_length
        
        results.append({
            'label': label,
            'prompt_length': prompt_length,
            'output_length': output_length,
            'total_time': total_time,
            'per_token_time': per_token_time,
            'peak_memory': peak_memory
        })
        
        print(f"\n{label}:")
        print(f"  Prompt tokens: {prompt_length}")
        print(f"  Generated tokens: {output_length}")
        print(f"  Total inference time: {total_time:.4f}s")
        print(f"  Per-token inference time: {per_token_time:.6f}s")
        print(f"  Peak memory: {peak_memory:.2f} MB")
    
    return results

def profile_inference_vs_output_size(model, encode, ctx, device):
    """Profile inference time vs output size"""
    print("\n" + "="*60)
    print("PROFILING: Inference Time vs Output Size")
    print("="*60)
    
    prompt_text = "The future of artificial intelligence is " * 5
    prompt_ids = encode(prompt_text)
    prompt_ids = prompt_ids[:200]  # Fixed input size
    prompt_length = len(prompt_ids)
    
    output_sizes = [10, 25, 50, 100, 200]
    results = []
    
    for output_size in output_sizes:
        x = torch.tensor(prompt_ids, dtype=torch.long, device=device)[None, ...]
        
        # Warmup
        with torch.no_grad():
            with ctx:
                _ = model.generate(x, 5, temperature=0.8, top_k=200)
        
        # Measure
        torch.cuda.synchronize() if device == 'cuda' else None
        start_time = time.time()
        
        memory_tracker = MemoryTracker(device)
        memory_tracker.reset()
        memory_tracker.track()
        
        with torch.no_grad():
            with ctx:
                y = model.generate(x, output_size, temperature=0.8, top_k=200)
        
        memory_tracker.track()
        torch.cuda.synchronize() if device == 'cuda' else None
        end_time = time.time()
        
        total_time = end_time - start_time
        per_token_time = total_time / output_size
        peak_memory = memory_tracker.peak_memory
        
        results.append({
            'output_size': output_size,
            'total_time': total_time,
            'per_token_time': per_token_time,
            'peak_memory': peak_memory
        })
        
        print(f"\nOutput size: {output_size} tokens")
        print(f"  Total inference time: {total_time:.4f}s")
        print(f"  Per-token inference time: {per_token_time:.6f}s")
        print(f"  Peak memory: {peak_memory:.2f} MB")
    
    return results

def plot_results(input_results, output_results):
    """Create visualizations of profiling results"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Extract data from input size results
    input_sizes = [r['prompt_length'] for r in input_results]
    total_times_input = [r['total_time'] for r in input_results]
    per_token_times_input = [r['per_token_time'] * 1000 for r in input_results]  # Convert to ms
    memory_input = [r['peak_memory'] for r in input_results]
    
    # Extract data from output size results
    output_sizes = [r['output_size'] for r in output_results]
    total_times_output = [r['total_time'] for r in output_results]
    per_token_times_output = [r['per_token_time'] * 1000 for r in output_results]  # Convert to ms
    memory_output = [r['peak_memory'] for r in output_results]
    
    # Plot 1: Total time vs input size
    axes[0, 0].plot(input_sizes, total_times_input, 'o-', linewidth=2, markersize=8, color='blue')
    axes[0, 0].set_xlabel('Input Prompt Size (tokens)', fontsize=11)
    axes[0, 0].set_ylabel('Total Inference Time (seconds)', fontsize=11)
    axes[0, 0].set_title('Total Inference Time vs Input Prompt Size', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Per-token time vs input size
    axes[0, 1].plot(input_sizes, per_token_times_input, 's-', linewidth=2, markersize=8, color='green')
    axes[0, 1].set_xlabel('Input Prompt Size (tokens)', fontsize=11)
    axes[0, 1].set_ylabel('Per-Token Inference Time (ms)', fontsize=11)
    axes[0, 1].set_title('Per-Token Inference Time vs Input Prompt Size', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Total time vs output size
    axes[1, 0].plot(output_sizes, total_times_output, 'o-', linewidth=2, markersize=8, color='red')
    axes[1, 0].set_xlabel('Output Size (tokens)', fontsize=11)
    axes[1, 0].set_ylabel('Total Inference Time (seconds)', fontsize=11)
    axes[1, 0].set_title('Total Inference Time vs Output Size', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Per-token time vs output size
    axes[1, 1].plot(output_sizes, per_token_times_output, 's-', linewidth=2, markersize=8, color='orange')
    axes[1, 1].set_xlabel('Output Size (tokens)', fontsize=11)
    axes[1, 1].set_ylabel('Per-Token Inference Time (ms)', fontsize=11)
    axes[1, 1].set_title('Per-Token Inference Time vs Output Size', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('profiling_results.png', dpi=150, bbox_inches='tight')
    print("\n✓ Profiling plots saved to 'profiling_results.png'")
    plt.show()

def main():
    print("GPT Model Inference Profiling")
    print("="*60)
    
    # Load model and setup
    model, ctx = load_model('gpt2', device=device, dtype='float16')
    encode, decode = setup_tokenizer()
    
    # Run profiling experiments
    input_results = profile_inference_vs_input_size(model, encode, decode, ctx, device)
    output_results = profile_inference_vs_output_size(model, encode, ctx, device)
    
    # Print summary
    print("\n" + "="*60)
    print("PROFILING SUMMARY")
    print("="*60)
    print("\nInput Size Experiment:")
    for r in input_results:
        print(f"  {r['label']}: {r['total_time']:.4f}s total, {r['per_token_time']*1000:.3f}ms per token")
    
    print("\nOutput Size Experiment:")
    for r in output_results:
        print(f"  {r['output_size']} tokens: {r['total_time']:.4f}s total, {r['per_token_time']*1000:.3f}ms per token")
    
    # Generate plots
    plot_results(input_results, output_results)
    
    print("\n✓ Profiling complete!")

if __name__ == '__main__':
    main()
