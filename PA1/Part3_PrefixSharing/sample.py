"""
Sample from a trained model with Prefix Sharing and KV Cache Reuse.
Implements radix tree for efficient reuse of KV caches across prompts with shared prefixes.
"""

import os
from contextlib import nullcontext
import torch
import tiktoken
from model import GPTConfig, GPT
import time
from typing import List, Tuple, Optional, Dict, Any

# Settings
init_from = 'gpt2'
temperature = 0.8
top_k = 200
seed = 1337
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16'

# Setup
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# Model and tokenizer setup
print(f"Loading pre-trained {init_from} model...")
model = GPT.from_pretrained(init_from, dict(dropout=0.0))
model.eval()
model.to(device)

print("Loading GPT-2 tokenizer...")
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)


class RadixTreeNode:
    """
    Node in a radix tree for storing token sequences and their KV caches.
    
    Each node stores:
    - tokens: contiguous sequence of tokens stored at this node
    - kv_cache: cached K, V values for tokens up to this node
    - children: dictionary mapping next token(s) to child nodes
    """
    def __init__(self, tokens: List[int] = None, kv_cache: Optional[List] = None):
        self.tokens = tokens if tokens is not None else []
        self.kv_cache = kv_cache
        self.children: Dict[int, 'RadixTreeNode'] = {}
    
    def add_tokens(self, tokens: List[int], kv_cache: Optional[List] = None):
        """Add tokens and their cache to this node or its descendants."""
        if not tokens:
            return
        
        current = self
        remaining = tokens
        
        while remaining:
            # Try to find a child node that matches
            next_token = remaining[0]
            
            if next_token in current.children:
                # Follow existing path
                child = current.children[next_token]
                # Check if we can extend this child
                match_len = 0
                for i in range(min(len(remaining), len(child.tokens))):
                    if remaining[i] == child.tokens[i]:
                        match_len += 1
                    else:
                        break
                
                if match_len == len(child.tokens):
                    # All tokens in child match, continue
                    current = child
                    remaining = remaining[match_len:]
                else:
                    # Partial match: need to split node
                    # Create new intermediate node
                    matched_tokens = child.tokens[:match_len]
                    remaining_child_tokens = child.tokens[match_len:]
                    remaining_input_tokens = remaining[match_len:]
                    
                    # Create intermediate node
                    intermediate = RadixTreeNode(matched_tokens, child.kv_cache)
                    
                    # Move old child as child of intermediate
                    intermediate.children[remaining_child_tokens[0]] = RadixTreeNode(
                        remaining_child_tokens, None  # Cache should be recomputed
                    )
                    
                    # Replace in parent
                    current.children[next_token] = intermediate
                    
                    # Continue with remaining
                    if remaining_input_tokens:
                        # Recursively add remaining tokens
                        current = intermediate
                        remaining = remaining_input_tokens
                    else:
                        break
            else:
                # Create new child for this token
                new_child = RadixTreeNode(remaining, kv_cache)
                current.children[next_token] = new_child
                break
    
    def find_prefix(self, tokens: List[int]) -> Tuple['RadixTreeNode', int, List[int]]:
        """
        Find the longest matching prefix in the tree.
        
        Returns:
            (node, matched_length, remaining_tokens)
        """
        if not tokens:
            return self, 0, []
        
        current = self
        matched = 0
        remaining = tokens
        
        while remaining:
            next_token = remaining[0]
            
            if next_token not in current.children:
                break
            
            child = current.children[next_token]
            
            # Check how many tokens match
            match_len = 0
            for i in range(min(len(remaining), len(child.tokens))):
                if remaining[i] == child.tokens[i]:
                    match_len += 1
                else:
                    break
            
            if match_len > 0:
                matched += match_len
                remaining = remaining[match_len:]
                current = child
                
                if match_len < len(child.tokens):
                    # Partial match
                    break
            else:
                break
        
        return current, matched, remaining


def process_batch_with_prefix_sharing(prompts: List[str], max_new_tokens: int, 
                                     model: GPT, encode, decode, device, ctx):
    """
    Process a batch of prompts with prefix sharing.
    
    Args:
        prompts: List of text prompts
        max_new_tokens: Number of tokens to generate
        model: GPT model
        encode: Tokenizer encode function
        decode: Tokenizer decode function
        device: Device to use
        ctx: Autocast context
    
    Returns:
        List of generated outputs with timing info
    """
    # Encode all prompts
    prompt_ids = [encode(p) for p in prompts]
    
    # Build radix tree with first prompt
    tree = RadixTreeNode()
    
    results = []
    
    # Global timing
    torch.cuda.synchronize() if device_type == 'cuda' else None
    start_time = time.time()
    
    with torch.no_grad():
        with ctx:
            for i, (prompt_text, ids) in enumerate(zip(prompts, prompt_ids)):
                # Find longest matching prefix in tree
                node, matched_len, remaining_ids = tree.find_prefix(ids)
                
                print(f"\n--- Prompt {i+1} ---")
                print(f"Prompt: {prompt_text[:50]}...")
                print(f"Total tokens: {len(ids)}")
                print(f"Matched prefix length: {matched_len}")
                print(f"Remaining tokens to process: {len(remaining_ids)}")
                
                # If entire prompt is cached, reuse cache
                if matched_len == len(ids) and node.kv_cache is not None:
                    print("✓ Full cache hit! Reusing cached KV values.")
                    kv_cache = node.kv_cache
                    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
                else:
                    if matched_len > 0 and node.kv_cache is not None:
                        print(f"✓ Partial cache hit! Reusing {matched_len} tokens.")
                        kv_cache = node.kv_cache
                        # Process remaining tokens
                        if remaining_ids:
                            x_remaining = torch.tensor(remaining_ids, dtype=torch.long, device=device)[None, ...]
                            logits, _, kv_cache = model(x_remaining, kv_cache=kv_cache, 
                                                        use_causal_mask=True, mask_offset=matched_len)
                    else:
                        # No cache: process from scratch
                        print("✗ No cache available. Processing from scratch.")
                        kv_cache = None
                        x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]
                        logits, _, kv_cache = model(x, kv_cache=kv_cache)
                
                # Generate new tokens
                x = torch.tensor(ids + remaining_ids if remaining_ids else ids, 
                               dtype=torch.long, device=device)[None, ...]
                
                for j in range(max_new_tokens):
                    idx_cond = x if x.size(1) <= model.config.block_size else x[:, -model.config.block_size:]
                    logits, _, kv_cache = model(idx_cond[:, [-1]], kv_cache=kv_cache)
                    
                    logits = logits[:, -1, :] / temperature
                    if top_k is not None:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float('Inf')
                    
                    probs = torch.nn.functional.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                    x = torch.cat((x, idx_next), dim=1)
                
                # Store in tree for future use
                full_prompt_ids = ids + remaining_ids if remaining_ids else ids
                tree.add_tokens(full_prompt_ids, kv_cache if matched_len > 0 else None)
                
                # Decode output
                output = decode(x[0].tolist())
                results.append({
                    'prompt': prompt_text,
                    'output': output,
                    'prompt_tokens': len(ids),
                    'cache_matched': matched_len
                })
                
                print(f"Generated output: {output[:100]}...")
    
    torch.cuda.synchronize() if device_type == 'cuda' else None
    end_time = time.time()
    
    total_time = end_time - start_time
    
    return results, total_time


def main():
    """Main function for batch processing with prefix sharing."""
    print("="*70)
    print("Batch Processing with Prefix Sharing")
    print("="*70)
    
    # Define a batch of prompts with shared prefixes
    # Common prefix: "The quick brown fox"
    # Different suffixes and outputs
    prompts = [
        "The quick brown fox jumps over the lazy dog. What did the fox do?",
        "The quick brown fox jumps over the fence. How did it jump?",
        "The quick brown fox was very clever. Why was it clever?",
        "The quick brown fox and the cat. Did they meet?",
        "The lazy dog slept peacefully. Where was it?",  # Different base
    ]
    
    max_new_tokens = 50
    
    print(f"\nProcessing {len(prompts)} prompts with shared prefixes...")
    print(f"Max new tokens: {max_new_tokens}\n")
    
    results, total_time = process_batch_with_prefix_sharing(
        prompts, max_new_tokens, model, encode, decode, device, ctx
    )
    
    # Summary
    print("\n" + "="*70)
    print("BATCH PROCESSING SUMMARY")
    print("="*70)
    
    total_cache_hits = sum(1 for r in results if r['cache_matched'] > 0)
    avg_prefix_matched = sum(r['cache_matched'] for r in results) / len(results)
    
    for i, result in enumerate(results, 1):
        print(f"\nPrompt {i}:")
        print(f"  Cache matched: {result['cache_matched']} tokens")
        print(f"  Status: {'✓ Cache hit' if result['cache_matched'] > 0 else '✗ No cache'}")
    
    print(f"\n{'='*70}")
    print(f"Total cache hits: {total_cache_hits}/{len(prompts)}")
    print(f"Average prefix matched: {avg_prefix_matched:.1f} tokens")
    print(f"Total processing time: {total_time:.4f}s")
    print("="*70)


if __name__ == '__main__':
    main()
