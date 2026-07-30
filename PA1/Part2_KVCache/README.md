# Part 2: KV Cache Implementation for Efficient Generation

## Overview
This part implements KV (Key-Value) caching in the GPT model to significantly speed up autoregressive token generation. Instead of recomputing attention for all previous tokens, we cache their keys and values and reuse them.

## Problem Addressed
In the baseline model, during generation:
- Each new token requires a forward pass through the entire sequence (prompt + previously generated tokens)
- The attention computation for tokens is O(n²), where n is the sequence length
- This leads to quadratic increases in inference time as more tokens are generated

With KV caching:
- Prompt is processed once and keys/values are cached
- Each new token only computes Q, K, V for that single token
- We append the new K, V to the cache and reuse all previous K, V
- This reduces per-token computation to O(n) where n is sequence length

## Changes Made to Code

### File: `model.py`

#### 1. **Import Type Hints** (Line 6)
```python
from typing import Optional, Tuple
```
Added type hints for better code documentation and IDE support.

#### 2. **Modified CausalSelfAttention.forward()** (Lines 52-108)
**Original signature:** `forward(self, x)`
**New signature:** `forward(self, x, kv_cache=None)`

**Key changes:**

a) **Accept KV cache parameter:**
```python
def forward(self, x, kv_cache=None):
    """
    Args:
        x: Input tensor of shape (B, T, C) or (B, 1, C) if using cache
        kv_cache: Optional tuple of (k_cache, v_cache) from previous steps
                 Each has shape (B, nh, T_cached, hs)
    Returns:
        y: Output tensor
        new_kv_cache: Updated cache tuple
    """
```

b) **Cache concatenation (Lines 73-77):**
```python
if kv_cache is not None:
    k_cache, v_cache = kv_cache
    k = torch.cat([k_cache, k], dim=2)  # Append new k
    v = torch.cat([v_cache, v], dim=2)  # Append new v
```
**Explanation:** When cache exists, concatenate new K, V with cached values. Dimension 2 is the sequence dimension (nh, T, hs).

c) **Return cache with output (Lines 80-81):**
```python
new_kv_cache = (k, v)
```
Store the updated K, V for the next step.

d) **Modified attention computation:**
```python
T_full = k.shape[2]  # Full sequence length including cache
```
The attention now attends over the full cached sequence, but only new Q attends to it.

e) **Return tuple (Line 108):**
```python
return y, new_kv_cache
```
Both attention output and cache are returned.

#### 3. **Modified Block.forward()** (Lines 128-143)
**Original signature:** `forward(self, x)`
**New signature:** `forward(self, x, kv_cache=None)`

**Key changes:**

```python
def forward(self, x, kv_cache=None):
    attn_out, new_kv_cache = self.attn(self.ln_1(x), kv_cache)
    x = x + attn_out
    x = x + self.mlp(self.ln_2(x))
    return x, new_kv_cache
```
**Explanation:** Block receives cache, passes it to attention, gets back new cache, and returns it.

#### 4. **Modified GPT.forward()** (Lines 193-225)
**Original signature:** `forward(self, idx, targets=None)`
**New signature:** `forward(self, idx, targets=None, kv_cache=None)`

**Key changes:**

a) **Accept list of caches (one per block):**
```python
kv_cache: Optional list of caches. Length = n_layer.
         Each element is tuple (k_cache, v_cache)
```

b) **CRITICAL: Fixed position embeddings for cached tokens:**
```python
# Calculate position indices - account for cached sequence length
if kv_cache is not None and kv_cache[0] is not None:
    # Get the cached sequence length from first block's cache
    cache_length = kv_cache[0][0].size(2)  # k_cache shape: (B, nh, cache_len, hs)
    pos = torch.arange(cache_length, cache_length + t, dtype=torch.long, device=device)
else:
    pos = torch.arange(0, t, dtype=torch.long, device=device)
```

**Why this matters:**
- Without cache: token at index i gets position embedding for position i ✓
- With cache (WRONG): new token would get position 0 (breaks position awareness) ✗  
- With cache (CORRECT): new token gets position = cache_length (maintains correct position) ✓

**Example:**
```
Step 0: Process prompt [tok0, tok1, tok2] → positions [0, 1, 2] ✓
Step 1: Generate tok3 with cache_length=3 → position [3] ✓ (not [0]!)
Step 2: Generate tok4 with cache_length=4 → position [4] ✓ (not [0]!)
```

c) **Process through blocks with cache (Lines 216-222):**
```python
new_kv_cache = []
for i, block in enumerate(self.transformer.h):
    block_cache = kv_cache[i] if kv_cache is not None else None
    x, block_new_cache = block(x, block_cache)
    new_kv_cache.append(block_new_cache)
```
**Explanation:** Each block gets its own cache, processes the input, and returns updated cache.

d) **Return cache with outputs (Line 237):**
```python
return logits, loss, new_kv_cache
```
Now returns three values including the cache list.

#### 5. **New generate() Method Enhancement** (Lines 302-355)
**Original signature:** `generate(self, idx, max_new_tokens, ...)`
**New parameter:** `use_kv_cache=True`

**Key implementation (Lines 307-322):**

```python
kv_cache = None

for step in range(max_new_tokens):
    idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
    
    if use_kv_cache:
        if step == 0:
            # First step: process entire prompt
            logits, _, kv_cache = self(idx_cond, kv_cache=None)
        else:
            # Subsequent steps: only process last token
            logits, _, kv_cache = self(idx_cond[:, [-1]], kv_cache=kv_cache)
    else:
        # Without cache: process entire sequence
        logits, _, _ = self(idx_cond, kv_cache=None)
```

**Key insight:** 
- Step 0 (prompt): Process all prompt tokens, build cache
- Steps 1+: Only process the newly generated token with cached K, V

### File: `sample.py`

#### 1. **Simplified Structure**
The sample script is much cleaner:
- No checkpoint loading, only pre-trained models
- Two generation loops: one with cache, one without
- Clear timing comparisons

#### 2. **Dual Generation Loops** (Lines 70-118)

**Loop 1 - Without Cache (Baseline):**
```python
y = model.generate(x, max_new_tokens, ..., use_kv_cache=False)
```

**Loop 2 - With Cache (Optimized):**
```python
y = model.generate(x, max_new_tokens, ..., use_kv_cache=True)
```

#### 3. **Speedup Measurement** (Lines 123-130)
```python
speedup = time_without_cache / time_with_cache
print(f"SPEEDUP: {speedup:.2f}x faster with KV Cache")
```
Calculates and displays the performance improvement.

## How to Run

### Requirements
```bash
pip install torch tiktoken transformers
```

### Execution
```bash
# From Part2_KVCache directory
python sample.py
```

### Expected Output
```
Loading pre-trained gpt2 model...
Loading GPT-2 tokenizer...

======================================================================
GENERATION COMPARISON: With vs Without KV Cache
======================================================================

Generating 100 tokens with 3 samples...
Device: CUDA

--- Baseline: Without KV Cache ---
Sample 1:
[Generated text...]

Time (no cache): X.XXXX s
Throughput: XX.XX tokens/second

--- Optimized: With KV Cache ---
Time (with cache): X.XXXX s
Throughput: XX.XX tokens/second

======================================================================
SPEEDUP: X.XXx faster with KV Cache
```

## Technical Details

### Cache Structure
Each cache element is a tuple of (k_cache, v_cache):
- `k_cache`: Shape (batch_size, num_heads, cache_len, head_size)
- `v_cache`: Shape (batch_size, num_heads, cache_len, head_size)

### Generation Flow
```
Step 0 (Process Prompt):
  Input: prompt tokens (B, P)
  Position: [0, 1, 2, ..., P-1]
  Forward: Process all P tokens
  Output: Logits (B, P, vocab), Cache list with all K, V
  
Step 1 (Generate Token):
  Input: last generated token (B, 1)
  Position: [P] ← computed from cache_length
  Forward: Process 1 token with cached K, V
  Output: Logits (B, 1, vocab), Updated cache
  
Step 2 (Generate Token):
  Input: last generated token (B, 1)
  Position: [P+1] ← computed from cache_length
  Forward: Process 1 token with cached K, V
  Output: Logits (B, 1, vocab), Updated cache
```

**Critical:** Position must increment correctly at each step!

### Why Cache Works
For a prompt of length P and generating T new tokens:

**Without cache:**
- Step 0: Forward pass on P tokens
- Step 1: Forward pass on P+1 tokens
- Step 2: Forward pass on P+2 tokens
- ...
- Total: O(P² + PT) computation

**With cache:**
- Step 0: Forward pass on P tokens (cache built)
- Step 1: Forward pass on 1 token (K,V of 1 token computed, concatenated with cache)
- Step 2: Forward pass on 1 token
- ...
- Total: O(P² + PT_attention) where T_attention is just the attention computation

### Attention Masking
With KV caching, the causal mask behavior needs careful consideration:

- **With flash attention:** `is_causal=True` still works because attention is from new Q to full K,V
- **Without flash:** Manual mask is applied over full sequence including cache
- **Key point:** New tokens can attend to all past tokens (cached), maintaining causality

### Position Embeddings with KV Cache (CRITICAL!)

**The Problem:**
When using KV cache, if we only pass the last token to the forward pass, we must ensure it receives the **correct position embedding**.

**Without the fix:**
```python
Step 0: Process tokens [0,1,2,3,4] at positions [0,1,2,3,4] ✓
Step 1: Process token [5] but position is computed as [0] ✗ WRONG!
Step 2: Process token [6] but position is computed as [0] ✗ WRONG!
```

**With the fix:**
```python
Step 0: Process tokens [0,1,2,3,4] at positions [0,1,2,3,4] ✓
Step 1: cache_length=5, process token [5] at position [5] ✓ CORRECT!
Step 2: cache_length=6, process token [6] at position [6] ✓ CORRECT!
```

**Implementation:**
```python
if kv_cache is not None and kv_cache[0] is not None:
    cache_length = kv_cache[0][0].size(2)  # Get cached sequence length
    pos = torch.arange(cache_length, cache_length + t, ...)  # Offset by cache
else:
    pos = torch.arange(0, t, ...)  # Normal sequential positions
```

**Why it matters:**
- Position embeddings encode absolute position in the sequence
- Transformers use position to understand token order and relationships
- Incorrect positions lead to degraded generation quality and coherence
- With wrong positions, the model "forgets" where it is in the sequence

### Memory Trade-off
**Pros:**
- Much faster generation (2-20x speedup depending on sequence length)
- Each token generation is now O(hidden_size × cache_length) instead of O(cache_length²)

**Cons:**
- Stores K, V for all layers in memory
- Cache size: `num_layers × batch_size × num_heads × cache_length × head_size`
- For GPT-2 (12 layers, 768 hidden): ~40KB per cached token per batch item

## Expected Performance Gains

With KV caching, typical speedups are:

- **Short generation (10 tokens):** 1.5-2x faster
- **Medium generation (100 tokens):** 5-10x faster  
- **Long generation (500+ tokens):** 15-20x faster

The speedup increases with longer sequences because the relative cost of recomputation becomes more apparent.

## Extension Ideas

1. **Batch processing:** Process multiple prompts with shared cache
2. **Cache pruning:** Discard old cache entries to save memory
3. **Selective caching:** Cache only important layers
4. **Profile memory usage:** Measure cache memory consumption

## Comparison: Without Cache Baseline

If you want to analyze pure performance without KV cache, modify sample.py:
```python
y = model.generate(x, max_new_tokens, use_kv_cache=False)
```

This runs the original model behavior where every generation step reprocesses the entire sequence.

## Notes

- KV cache is initialized as `None` and built during first prompt processing
- The cache structure is maintained across all transformer layers
- Generation is deterministic when using same seed
- The speedup is more pronounced on GPU; CPU benefits are smaller due to different bottlenecks

## Common Pitfalls and Fixes

### ⚠️ Positional Embedding Bug (FIXED in this implementation)

**Symptom:** Generated text degrades in quality or becomes incoherent when using KV cache.

**Root Cause:** When only passing the last token with KV cache, position embeddings were being computed from position 0 instead of the actual position in the sequence.

**The Bug:**
```python
# WRONG - resets position to 0 every step
pos = torch.arange(0, t, ...)  # When t=1, pos=[0] ✗
```

**The Fix:**
```python
# CORRECT - uses cache length to get actual position
if kv_cache is not None and kv_cache[0] is not None:
    cache_length = kv_cache[0][0].size(2)
    pos = torch.arange(cache_length, cache_length + t, ...)  # pos=[actual_position] ✓
```

**Impact:** Without this fix, every generated token thinks it's at position 0, completely breaking the model's positional awareness!

**How to verify:** Compare outputs with and without cache - they should be identical (given same seed). If quality differs, position embeddings are likely wrong.
