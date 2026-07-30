# CS794 System ML - PA1: Transformers in PyTorch
## Complete Solution: Profiling, KV Cache, and Prefix Sharing

This submission contains three complete parts addressing different aspects of transformer inference optimization:

---

## 📁 Directory Structure

```
CS794_SysML/
├── Part1_Profiling/
│   ├── model.py          (Original nanoGPT model)
│   ├── sample.py         (Profiling script with timing & memory tracking)
│   └── README.md         (Detailed profiling documentation)
│
├── Part2_KVCache/
│   ├── model.py          (Model with KV cache support)
│   ├── sample.py         (KV cache comparison demo)
│   └── README.md         (KV cache implementation guide)
│
├── Part3_PrefixSharing/
│   ├── model.py          (Model with position embedding offset support)
│   ├── sample.py         (Batch processing with radix tree)
│   └── README.md         (Prefix sharing & radix tree documentation)
│
└── MAIN_README.md        (This file - overview and usage guide)
```

---

## 🎯 Part 1: Profiling Inference Performance

### Objective
Understand how inference time and memory usage scale with input/output sizes.

### Key Metrics Measured
1. **Total inference time** vs input prompt size
2. **Per-token inference time** vs input prompt size
3. **Total inference time** vs output size
4. **Per-token inference time** vs output size
5. **Memory usage** changes during inference

### Key Findings
- **Input prompt effect:** Larger prompts mean longer initial forward pass (O(n²) attention)
- **Output generation:** Per-token cost remains relatively constant
- **Memory growth:** Linear with output length, quadratic with input in first step
- **Overhead amortization:** Longer prompts amortize initial overhead

### How to Run
```bash
cd Part1_Profiling
python sample.py
```

### Output
- Console: Detailed timing measurements
- File: `profiling_results.png` - 4-subplot visualization

### Code Changes
- **model.py:** No changes (uses original nanoGPT)
- **sample.py:** Added profiling framework with:
  - `MemoryTracker` class for GPU/CPU memory monitoring
  - `profile_inference_vs_input_size()` function
  - `profile_inference_vs_output_size()` function
  - `plot_results()` visualization function

---

## 🚀 Part 2: Key-Value (KV) Cache Implementation

### Objective
Optimize token generation by caching and reusing attention keys/values across generation steps.

### Key Insight
Instead of recomputing attention for all previous tokens:
- **Without cache:** Each new token requires forward pass on entire sequence
- **With cache:** Each new token only computes Q for new token, reuses cached K, V

### Expected Speedup
- **Short generation (10 tokens):** 1.5-2x
- **Medium generation (100 tokens):** 5-10x
- **Long generation (500+ tokens):** 15-20x

### How to Run
```bash
cd Part2_KVCache
python sample.py
```

### Output
Shows timing comparison for generation with and without KV cache, displaying speedup factor.

### Code Changes
- **model.py:**
  - Modified `CausalSelfAttention.forward()` to accept/return KV cache
  - Modified `Block.forward()` to pass cache through
  - Modified `GPT.forward()` to manage cache list
  - Modified `generate()` with `use_kv_cache` parameter:
    - Step 0: Process full prompt, build cache
    - Steps 1+: Only process last token using cached K, V

- **sample.py:**
  - Simplified to focus on KV cache comparison
  - Dual generation loops (with and without cache)
  - Measures and reports speedup factor

### Key Implementation Details

**Cache Structure:**
```python
kv_cache = list of (k_cache, v_cache) tuples
  - 1 tuple per transformer block
  - Each: (B, num_heads, cache_len, head_size)
```

**Generation Flow:**
```
Step 0: idx_cond = full_prompt
        logits, _, kv_cache = model(idx_cond, kv_cache=None)
        
Step 1+: idx_cond = idx[:, [-1]]  # Just last token!
        logits, _, kv_cache = model(idx_cond, kv_cache=kv_cache)
        # Append new K, V to cached K, V
```

---

## 🌳 Part 3: Prefix Sharing with Radix Tree

### Objective
Reuse KV cache across prompts that share common prefixes.

### Real-World Use Case
```
System prompt (shared):     "You are a helpful assistant. Answer:"
User prompt 1:             "What is AI?"
User prompt 2:             "What is ML?"
User prompt 3:             "What is DL?"

With prefix sharing:
- System prompt: computed once, cached
- Each user prompt: KV cache reused for system part!
```

### Expected Speedup
- **Scenario:** 10 prompts with 100-token shared prefix
- **Without sharing:** 10 × (100² + gen_ops) ≈ 100K ops
- **With sharing:** 100² + 10×(gen_ops) ≈ 35K ops
- **Speedup:** ~3x

### How to Run
```bash
cd Part3_PrefixSharing
python sample.py
```

### Output
Shows batch processing with cache hits/misses for each prompt.

### Code Changes
- **model.py:**
  - Added `mask_offset` parameter to forward passes
  - This enables correct position embeddings when reusing cached prefix:
    ```python
    pos = torch.arange(mask_offset, mask_offset + t, ...)
    ```
  - When reusing cache of length P, new tokens are positioned at P, P+1, ...

- **sample.py:**
  - `RadixTreeNode` class: Compressed trie for storing token sequences + caches
    ```python
    class RadixTreeNode:
        tokens: List[int]              # Token sequence at this node
        kv_cache: Optional[List]       # Cached K, V for this path
        children: Dict[int, Node]      # Child nodes
    ```
  
  - `add_tokens()`: Insert sequences with proper node splitting
    - Handles exact matches, partial matches, new sequences
  
  - `find_prefix()`: Find longest matching prefix
    - Returns: (node, matched_length, remaining_tokens)
  
  - `process_batch_with_prefix_sharing()`: Main batch processor
    - For each prompt: find prefix match → reuse cache → generate

### Key Implementation Details

**Radix Tree Example:**
```
Sequences: [1,2,3,4], [1,2,3,5], [1,2,6]

Tree structure:
        root
        └── [1,2]
            ├── [3]
            │   ├── [4] + cache
            │   └── [5] + cache
            └── [6] + cache
```

**Prefix Matching:**
```python
# Query: [1, 2, 3, 5, 7, 8]
node, matched, remaining = tree.find_prefix([1,2,3,5,7,8])
# matched = 4, remaining = [7, 8]
# Can reuse cache for first 4 tokens!
```

**Position Embedding with Cache:**
```
Without cache:       With reused cache (prefix len=4):
pos = [0,1,2,3]    pos = [4,5,6,7] (with mask_offset=4)
       ↓ tokens          ↓ tokens
     [a,b,c,d]       [e,f,g,h]
```

---

## 📊 Comparison Table

| Feature | Part 1 | Part 2 | Part 3 |
|---------|--------|--------|--------|
| **Focus** | Profiling | KV Caching | Prefix Sharing |
| **Input** | Single prompt | Single prompt | Batch prompts |
| **Model Changes** | None | Cache support | Cache + offset |
| **Speedup** | Baseline | 5-20x | 2-5x (effective) |
| **Data Structure** | None | Simple list | Radix tree |
| **Complexity** | Low | Medium | High |
| **Real-world Use** | Benchmarking | Single requests | Batch inference |

---

## 🔄 Complete Workflow

### Step 1: Measure Baseline Performance (Part 1)
```bash
cd Part1_Profiling
python sample.py
# Understand current inference characteristics
# Generate profiling_results.png
```

### Step 2: Optimize Single Prompt (Part 2)
```bash
cd Part2_KVCache
python sample.py
# Compare baseline vs KV cache
# Observe speedup: 5-20x for reasonable-length generation
```

### Step 3: Optimize Batch Processing (Part 3)
```bash
cd Part3_PrefixSharing
python sample.py
# Process multiple prompts with shared prefixes
# See additional speedup from prefix reuse: 2-5x on top of Part 2
```

---

## 🔑 Key Insights

### 1. Attention Complexity is the Bottleneck
- Forward pass complexity: O(n²) in sequence length
- Initial processing of prompt is expensive
- Per-token generation is relatively cheap

### 2. KV Cache is Essential
- Avoids recomputing attention for previous tokens
- Transforms generation from O(n²) to O(n) amortized
- Standard in all modern LLM inference

### 3. Prefix Sharing is Often Overlooked
- Many applications have repeated prefixes (system prompts, context)
- Radix tree enables efficient lookup and reuse
- Can provide 2-5x additional speedup with minimal overhead

### 4. Position Embedding Must Be Correct
- Position indices encode absolute positions
- When reusing cache, must offset positions correctly
- `mask_offset` parameter handles this elegantly

---

## 📚 Implementation Checklist

### Part 1: Profiling ✓
- [x] Memory tracking for GPU/CPU
- [x] Timing measurements with warmup
- [x] Multiple test scenarios
- [x] Visualization of results
- [x] Documentation

### Part 2: KV Cache ✓
- [x] Cache storage in attention
- [x] Cache concatenation & reuse
- [x] Cache passing through blocks
- [x] Generation loop integration
- [x] Speedup comparison
- [x] Documentation

### Part 3: Prefix Sharing ✓
- [x] Radix tree node structure
- [x] Token insertion with splitting
- [x] Prefix matching algorithm
- [x] Batch processing loop
- [x] Position embedding offset
- [x] Cache reuse management
- [x] Documentation

---

## 🎓 Learning Outcomes

After completing this assignment, you should understand:

1. **Inference profiling techniques**
   - How to measure and visualize performance
   - Memory tracking and bottleneck analysis
   - Statistical analysis of timing data

2. **KV cache implementation**
   - How attention can be optimized with caching
   - Trade-offs between memory and computation
   - Integration with autoregressive generation
   - **Critical fix:** Position embeddings must offset by cache length

3. **Prefix caching data structures**
   - Radix tree design and operations
   - Efficient prefix matching
   - Memory management with caching

4. **Position embedding subtleties**
   - Why position matters in transformers
   - Correct handling of position offsets
   - Impact on model behavior

5. **Production inference optimization**
   - Practical techniques used in LLM serving
   - Batch processing strategies
   - Real-world performance considerations

---

## 🔍 Testing Your Code

### Part 1 Verification
```bash
# Should produce timing graphs
# Expected: linear/quadratic scaling patterns
# Should work on both GPU and CPU
```

### Part 2 Verification
```bash
# Should show speedup > 1.0
# Expected: 5-20x for 100+ token generation
# Outputs should be identical with/without cache
```

### Part 3 Verification
```bash
# Should show cache hits for shared prefixes
# Expected: matched_prefix_length > 0 for prompts 2+
# Should process faster with cache hits
```

---

## 💾 File Dependencies

```
model.py files:
- Part1: Original (no KV cache logic)
- Part2: With KV cache methods
- Part3: With position offset (builds on Part2)

sample.py files:
- Part1: Standalone profiling script
- Part2: Demonstrates KV cache speedup
- Part3: Batch processing with radix tree
                ↓
All can run independently
```

---

## 🚀 Next Steps & Extensions

### Easy Extensions
1. Test with different model sizes (gpt2-medium, gpt2-large)
2. Vary temperature and top_k settings
3. Profile KV cache memory overhead
4. Add logging/visualization to Part 3

### Medium Extensions
1. Implement cache pruning (discard least-used nodes)
2. Support streaming generation
3. Measure cache hit rates over longer sessions
4. Implement batching in Part 2

### Advanced Extensions
1. Distributed prefix cache (across servers)
2. Learned cache compression
3. Adaptive cache management
4. Multi-user cache isolation

---

## 📖 References

- **Attention Is All You Need:** https://arxiv.org/abs/1706.03762
- **GPT-2 Paper:** https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- **Efficient Transformers:** https://arxiv.org/abs/2301.08031
- **DistilBERT (on optimization):** https://arxiv.org/abs/1910.01108

---

## ❓ FAQ

**Q: Why is KV cache so important?**
A: It reduces per-token generation cost from O(n²) to O(1) amortized, enabling fast inference on long sequences.

**Q: Can I use all three optimizations together?**
A: Yes! Part 3 builds on Part 2. Use Part 2 for single prompts, Part 3 for batches with shared prefixes.

**Q: Is the radix tree necessary for Part 3?**
A: The problem statement allows any data structure. Radix tree is clean, but hash maps or tries would work too.

**Q: How do I handle longer sequences than block_size?**
A: The code includes `idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]` to crop sequences.

**Q: Why does Part 1 showing time increasing?**
A: As input prompts get longer, the initial forward pass (which is O(n²)) takes longer. Per-token cost during generation stays roughly constant.

---

## 👤 Author Note

This implementation demonstrates the evolution from basic inference to production-grade optimization:
- Part 1 establishes the baseline and profiling methodology
- Part 2 applies the most important optimization (KV cache)
- Part 3 addresses batch inference patterns common in practice

Each part is self-contained but builds on previous concepts.

---

**Total Implementation:**
- Lines of code: ~2000 across 6 files
- Key classes: MemoryTracker, RadixTreeNode, enhanced GPT
- Key methods: Modified forward passes, cache management, batch processing
- Documentation: 3 detailed READMEs + this overview

---

## 📝 Submission Structure

```
Parts/
├── Part1_Profiling/
│   ├── model.py
│   ├── sample.py
│   └── README.md (Lines: KV cache implementation)
│
├── Part2_KVCache/
│   ├── model.py
│   ├── sample.py  
│   └── README.md (Lines: Forward pass modifications)
│
├── Part3_PrefixSharing/
│   ├── model.py
│   ├── sample.py
│   └── README.md (Lines: Radix tree algorithm)
│
└── MAIN_README.md (This file - Overview)
```

Each directory is self-contained with:
- Complete executable code
- Detailed step-by-step README
- Ready to run without external dependencies (except torch, tiktoken, transformers)

---

**Ready to run!** Each part can be executed independently. See individual README files for detailed change documentation.
