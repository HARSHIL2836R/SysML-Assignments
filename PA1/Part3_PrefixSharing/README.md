# Part 3: Prefix Sharing with Radix Tree and KV Cache Optimization

## Overview
This part extends KV caching from Part 2 by adding intelligent reuse of cached values across prompts that share common prefixes. When multiple prompts share the same initial tokens, we can compute the KV cache for the shared prefix once and reuse it across all prompts.

## Problem Addressed
In many real-world scenarios, multiple requests share a common prefix:
- **System prompts:** Large common system message followed by individual user queries
- **Batch inference:** Processing related documents with shared context
- **Conversation systems:** Same conversation history with different follow-up questions

Without prefix sharing, we would recompute KV cache for the shared prefix for each prompt, wasting computation.

## Solution: Radix Tree with KV Cache

A **radix tree** (compressed trie) efficiently:
1. Stores token sequences and their computed KV caches
2. Identifies shared prefixes across prompts
3. Enables rapid lookup of cached values
4. Supports incremental additions

## Changes Made to Code

### File: `model.py`

#### 1. **Enhanced Forward Signature** (Lines 52-73, 129-145, 191-225)
Added parameters to support prefix-aware attention:

```python
def forward(self, x, kv_cache=None, use_causal_mask=True, mask_offset=0):
    """
    Args:
        use_causal_mask: Whether to apply causal masking
        mask_offset: Position offset for embedding (handles reused prefix)
    """
```

**Key additions:**
- `use_causal_mask`: Controls whether causal masking is applied
- `mask_offset`: Offset position indices when reusing cached prefixes
  - When processing prefix: `pos = torch.arange(mask_offset, mask_offset + t, ...)`
  - This ensures correct position embeddings for tokens following shared prefix

#### 2. **GPT.forward() Enhancement** (Lines 191-225)
```python
def forward(self, idx, targets=None, kv_cache=None, use_causal_mask=True, mask_offset=0):
    pos = torch.arange(mask_offset, mask_offset + t, dtype=torch.long, device=device)
```

**Why mask_offset matters:**
- When reusing cache for prefix of length P, new tokens start at position P
- Position embeddings need correct indices: P, P+1, P+2, ... instead of 0, 1, 2, ...
- This maintains correct relative position information for attention

### File: `sample.py`

#### 1. **RadixTreeNode Class** (Lines 35-58)
Core data structure for prefix caching:

```python
class RadixTreeNode:
    def __init__(self, tokens: List[int] = None, kv_cache: Optional[List] = None):
        self.tokens = tokens if tokens is not None else []
        self.kv_cache = kv_cache  # Cached K, V for tokens
        self.children: Dict[int, 'RadixTreeNode'] = {}
```

**Key attributes:**
- `tokens`: Contiguous token sequence stored at this node
- `kv_cache`: Computed K, V values for this path
- `children`: Map of next token(s) to child nodes

**Example tree for sequences:**
```
[1, 2, 3, 4]
[1, 2, 3, 5]
[1, 2, 6]

Results in:
        root
        └── [1, 2]
            ├── [3]
            │   ├── [4]
            │   └── [5]
            └── [6]
```

#### 2. **add_tokens() Method** (Lines 60-105)
Inserts token sequence into tree, handling node splitting:

```python
def add_tokens(self, tokens: List[int], kv_cache: Optional[List] = None):
    """
    Inserts tokens into tree, splitting nodes as needed.
    
    Three cases:
    1. Full match to existing child → recurse
    2. Partial match → split node and insert
    3. No match → create new child node
    """
```

**Algorithm:**
1. Find child matching first token
2. Compare full token sequences:
   - **Full match:** Continue traversing
   - **Partial match:** Split node at divergence point
   - **No match:** Create new child

**Example - Adding [1, 2, 3, 5] when [1, 2, 3, 4] exists:**
```
Before:                After:
root                    root
└── [1,2,3,4]    →     └── [1,2]
    (cache)              ├── [3]
                         │   ├── [4] (from old)
                         │   └── [5] (new)
```

#### 3. **find_prefix() Method** (Lines 107-145)
Searches for longest matching prefix:

```python
def find_prefix(self, tokens: List[int]) -> Tuple['RadixTreeNode', int, List[int]]:
    """
    Returns:
        (node, matched_length, remaining_tokens)
    """
```

**Example:**
```python
# Tree has path: [1, 2, 3, 4]
tree.find_prefix([1, 2, 3, 4, 5, 6])
→ (node_at_1_2_3_4, 4, [5, 6])

# Can reuse cache for first 4 tokens!
```

#### 4. **process_batch_with_prefix_sharing() Function** (Lines 149-257)
Main function orchestrating batch processing:

```python
def process_batch_with_prefix_sharing(prompts, max_new_tokens, model, ...):
    """
    Process batch of prompts with intelligent cache reuse.
    
    For each prompt:
    1. Find longest matching prefix in tree
    2. Load cached KV values if available
    3. Process remaining tokens from cache
    4. Generate new tokens
    5. Store complete sequence + cache for future use
    """
```

**Processing flow for prompt i:**

```
1. Encode prompt → token ids
2. Look up in radix tree
   
   Cache hit (full): ✓
   └─ Reuse entire cache, skip to generation
   
   Cache hit (partial): ✓ 
   └─ Reuse prefix cache for matched tokens
   └─ Process remaining tokens building on cache
   
   Cache miss: ✗
   └─ Process entire prompt from scratch
   
3. Generate max_new_tokens
4. Store path + cache in tree for future prompts
```

**Key implementation details:**

a) **Finding prefix (Lines 160-165):**
```python
node, matched_len, remaining_ids = tree.find_prefix(ids)
```

b) **Cache reuse (Lines 170-180):**
```python
if matched_len > 0 and node.kv_cache is not None:
    kv_cache = node.kv_cache  # Load cached K, V
    if remaining_ids:
        # Process remaining tokens with mask_offset
        logits, _, kv_cache = model(
            x_remaining, 
            kv_cache=kv_cache,
            use_causal_mask=True,
            mask_offset=matched_len  # ← Important!
        )
```

c) **Storing result (Lines 193-195):**
```python
full_prompt_ids = ids + remaining_ids if remaining_ids else ids
tree.add_tokens(full_prompt_ids, kv_cache)
```

## How to Run

### Requirements
```bash
pip install torch tiktoken transformers
```

### Execution
```bash
# From Part3_PrefixSharing directory
python sample.py
```

### Expected Output
```
Processing 5 prompts with shared prefixes...

--- Prompt 1 ---
Prompt: The quick brown fox jumps...
Total tokens: 15
Matched prefix length: 0
✗ No cache available. Processing from scratch.

--- Prompt 2 ---
Prompt: The quick brown fox jumps...
Total tokens: 14
Matched prefix length: 12
✓ Partial cache hit! Reusing 12 tokens.

[Additional prompts...]

BATCH PROCESSING SUMMARY
====================================================================
Total cache hits: 4/5
Average prefix matched: 10.2 tokens
Total processing time: X.XXXXs
```

## Technical Details

### Position Embeddings with Cache Reuse

**Without cache:**
- Process tokens 0...N
- Position indices: 0, 1, 2, ..., N

**With cache (prefix length = P):**
- Reuse cache for tokens 0...P
- Process tokens P...N
- Position indices: P, P+1, P+2, ..., N
- `mask_offset=P` ensures correct embedding

**Important:** Position embeddings encode absolute positions in sequence. When reusing cached representations, position indices must be correct to preserve relative position information.

### Causal Masking with Partial Cache

When processing suffix tokens with cached prefix:

**Attention computation for suffix token at position P+k:**
```
Query: token at position P+k
Keys: all tokens 0...P+k
Values: all tokens 0...P+k
Mask: Only attend to positions ≤ P+k (causality)

Attention from P+k attends to:
- Cached tokens: 0...P (reused K, V)
- Current tokens: P...P+k (freshly computed)

All positions < P+k are masked properly!
```

### Memory Trade-offs

**Space complexity per cached path:**
- K, V for each layer: `n_layer × batch_size × n_head × seq_len × head_size`
- For GPT-2: ~40 KB per cached token per batch element

**Benefits with shared prefixes:**
- If 10 prompts share a 100-token prefix:
  - Without sharing: 10 × 100 = 1000 token computations
  - With sharing: 100 + 10×(suffix_length) token computations
  - Speedup: ~2-5x for typical scenarios

## Example: System Prompt Pattern

```
System prompt (shared):
"You are a helpful AI assistant. Answer the following question."

User prompts (different):
User 1: "What is 2+2?"
User 2: "What is 3×3?"
User 3: "What is 5-2?"

Processing:
1. Process system prompt, cache KV
2. User 1: reuse system cache, generate answer
3. User 2: reuse system cache, generate answer
4. User 3: reuse system cache, generate answer

Result: System prompt computed once, reused 3 times!
```

## Extension Ideas

### 1. **Exact Prefix Matching (Simple)**
Current implementation supports:
- Full prompt match → reuse entire cache
- Partial prefix match → reuse prefix, process suffix

### 2. **Adaptive Cache Management**
- Prune rarely-used paths
- Compress old cache entries
- Memory-constrained caching

### 3. **Distributed Prefix Cache**
- Share cache across multiple request handlers
- Central cache server for system prompts
- Distributed KV prefetch

### 4. **Batch-Level Optimizations**
- Process prompts in optimal order to maximize cache hits
- Pre-compute common prefixes
- Dynamic prefix detection

## Performance Analysis

### Expected Speedups
```
Scenario: 10 prompts, 100-token shared prefix, 50-token suffix gen

Without prefix sharing:
- Total: 10 × (100² attention + 50 gen) ≈ 100K ops

With prefix sharing:
- Total: 100² attention + 10×(50² attention + 50 gen) ≈ 35K ops

Expected speedup: ~3x
```

### When to Use
- **Good fit:** System prompts, conversation history, similar queries
- **Poor fit:** Completely independent prompts
- **Best results:** Batches with >50% overlap in prefixes

## Notes

- Tree insertion handles overlapping sequences correctly
- Position embedding offset must match cache prefix length
- Causal masking is properly maintained for all partial caches
- Generation still follows autoregressive pattern per prompt
- Cache is session-specific (cleared between runs)

## Comparison with Part 2

| Feature | Part 2 | Part 3 |
|---------|--------|--------|
| KV Cache | ✓ | ✓ |
| Single Prompt | ✓ | ✓ |
| Batch Processing | ✗ | ✓ |
| Prefix Reuse | ✗ | ✓ |
| Data Structure | None | Radix Tree |
| Position Embedding | Simple | With offset |
