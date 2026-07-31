# Systems for Machine Learning

GPU kernel optimization and transformer inference optimization, written from scratch in CUDA C++ and PyTorch.

Roughly 1,700 lines of CUDA and 1,800 lines of Python. Start with whichever topic interests you.

---

## Matrix multiplication in CUDA

A progression from a naive kernel to a register-tiled one, benchmarked against cuBLAS at each step.

| Stage | Code |
|---|---|
| CPU baseline, naive GPU kernel, coalesced GPU kernel, cuBLAS reference | [`PA2/PartA/partA_matmul.cu`](PA2/PartA/partA_matmul.cu) |
| Shared-memory tiling, three tile-size variants | [`PA2/PartB/partB_tiling.cu`](PA2/PartB/partB_tiling.cu) |
| Register tiling, 1x4 outputs per thread, bank-conflict-aware shared memory layout | [`PA2/PartC/partC_advanced.cu`](PA2/PartC/partC_advanced.cu) |

Each stage isolates one idea: first memory access order, then reuse through shared memory, then reuse through registers. Timing uses CUDA events with a warmup pass, and throughput is reported in TFLOP/s against the cuBLAS baseline.

## FlashAttention-style attention

[`PA3B&PA4/PA4.cu`](PA3B&PA4/PA4.cu), with a Python driver in [`PA4.py`](PA3B&PA4/PA4.py).

Attention computed tile-wise in SRAM using an online softmax recurrence, so the full N x N score matrix is never materialized. Working memory scales as O(N·d) instead of O(N²). The kernel handles the running max and running sum rescaling across tiles, which is the part that makes the single-pass formulation correct.

## Gradient checkpointing

[`PA3B&PA4/PA3.cu`](PA3B&PA4/PA3.cu).

A 4-layer MLP that discards intermediate activations on the forward pass and recomputes them during the backward pass, trading compute for peak memory. Includes the baseline non-checkpointed version alongside it for direct comparison.

## MLP forward pass, three ways

[`PA3/PartA/`](PA3/PartA)

- [`mlp_batched.cu`](PA3/PartA/mlp_batched.cu): all 32 samples in one pass through custom matmul and ReLU kernels
- [`mlp_streams.cu`](PA3/PartA/mlp_streams.cu): the batch split into 4 sub-batches, each on its own CUDA stream, overlapping transfer with compute
- [`mlp_pytorch.py`](PA3/PartA/mlp_pytorch.py): `nn.Linear` and `nn.ReLU` reference, timed the same way

[`plot_results.py`](PA3/PartA/plot_results.py) sweeps the model dimension and plots kernel time against N, with out-of-memory handling for the large end of the sweep.

## Transformer inference optimization

[`PA1/`](PA1), built on a nanoGPT-style model. Each part is a self-contained `model.py` and `sample.py` pair.

**[`Part1_Profiling/`](PA1/Part1_Profiling)** instruments generation with timing and memory tracking, including warmup handling and a scaling study across sequence lengths.

**[`Part2_KVCache/`](PA1/Part2_KVCache)** threads a key-value cache through the attention, block, model, and generate paths. The interesting part is position-offset correctness: cached entries carry their original positions, so a cached token attends exactly as it did when first computed.

**[`Part3_PrefixSharing/`](PA1/Part3_PrefixSharing)** adds a radix tree over cached prefixes so separate requests sharing a common prefix reuse the same cache entries. `mask_offset` handling keeps positional embeddings correct when a prefix is reused at a different offset, which is the subtle failure mode this design has to avoid.

## Also here

[`vector_add.cu`](vector_add.cu), a minimal CUDA kernel useful for checking a toolchain works.

---

## Building

The CUDA code here was compiled and run on [LeetGPU](https://leetgpu.com), so no local GPU is needed to try it. Paste a kernel in and run it.

Locally, CUDA files compile standalone:

```bash
nvcc -O3 -arch=sm_70 PA2/PartC/partC_advanced.cu -o partC && ./partC
```

Link cuBLAS where a file uses it:

```bash
nvcc -O3 -lcublas PA2/PartA/partA_matmul.cu -o partA && ./partA
```

Python parts need `torch`, `numpy`, `matplotlib`, and `tiktoken`. PA1 requires a [nanoGPT](https://github.com/karpathy/nanoGPT) checkout at `PA1/nanoGPT`.

## Attribution

PA1 builds on [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy, MIT licensed.
