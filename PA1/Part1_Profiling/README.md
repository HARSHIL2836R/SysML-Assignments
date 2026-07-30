# Part 1: Profiling Inference Time and Memory Usage

## Overview
This part involves profiling the inference performance of the GPT model to understand how inference time and memory usage scale with varying input prompt sizes and output lengths.

## Objective
1. Measure total inference time and per-token inference time as a function of input prompt size
2. Measure total inference time and per-token inference time as a function of output size
3. Track memory usage changes during inference
4. Analyze and document conclusions about inference overheads

## Changes Made to Code

### File: `model.py`
**Changes:** NONE - The model file is identical to the original nanoGPT implementation.
- No modifications to the GPT architecture are needed for profiling
- The model works as-is with the profiling wrapper in sample.py

### File: `sample.py`
**Major Changes:**

#### 1. **Import New Profiling Libraries** (Lines 10-12)
```python
import time
import matplotlib.pyplot as plt
import psutil
import numpy as np
```
**Explanation:** Added necessary libraries for:
- `time`: Measure inference duration
- `matplotlib`: Create visualization plots
- `psutil`: Monitor system memory usage
- `numpy`: Numerical operations if needed

#### 2. **Added MemoryTracker Class** (Lines 14-41)
This custom class tracks GPU/CPU memory usage during inference:

```python
class MemoryTracker:
    def __init__(self, device='cuda'):
        self.device = device
        self.peak_memory = 0
        self.memory_snapshots = []
    
    def get_memory_usage(self):
        """Returns current memory in MB"""
        # Uses torch.cuda.memory_allocated() for GPU
        # or psutil for CPU
    
    def reset(self):
        """Reset memory tracking state"""
    
    def track(self):
        """Record current memory usage"""
```

**Key Methods:**
- `get_memory_usage()`: Returns current memory in MB (CUDA if available, else CPU)
- `reset()`: Clears previous measurements
- `track()`: Records memory and updates peak

#### 3. **load_model() Function** (Lines 43-53)
Simplified model loading:
- Loads pretrained GPT-2 model
- Sets up autocast context for mixed precision
- Sets model to eval mode

#### 4. **setup_tokenizer() Function** (Lines 55-60)
Initializes the GPT-2 tokenizer using tiktoken library.

#### 5. **profile_inference_vs_input_size() Function** (Lines 62-135)
**Purpose:** Measure how inference time changes with varying input prompt sizes.

**Steps:**
1. Create test prompts of increasing length:
   - Very Short: 5 tokens
   - Short: 30 tokens
   - Medium: 70 tokens
   - Long: 200 tokens

2. For each prompt:
   - Encode text to token IDs
   - Clip to max 950 tokens (room for 50 output tokens)
   - Warmup: Run generation once to avoid cold-start overhead
   - Time: Measure total time for 50 tokens generation
   - Memory: Track peak memory usage

3. Calculate metrics:
   - Total inference time (seconds)
   - Per-token inference time (seconds)
   - Peak memory usage (MB)

**Output:** Prints results for each prompt size and returns list of measurements

#### 6. **profile_inference_vs_output_size() Function** (Lines 137-198)
**Purpose:** Measure how inference time changes with varying output lengths.

**Steps:**
1. Use fixed input prompt (200 tokens)
2. Generate outputs of different sizes:
   - 10 tokens
   - 25 tokens
   - 50 tokens
   - 100 tokens
   - 200 tokens

3. For each output size:
   - Run warmup generation
   - Measure total time for specified output length
   - Track memory usage
   - Calculate per-token time

**Key Insight:** This measures the incremental cost per additional token generated

#### 7. **plot_results() Function** (Lines 200-245)
Creates a 2x2 subplot visualization:

**Subplot 1 (Top-Left):** Total Time vs Input Size
- Shows how longer prompts affect total inference time
- Expected: Slight increase due to forward pass through more tokens in first step

**Subplot 2 (Top-Right):** Per-Token Time vs Input Size
- Normalized time per output token
- Shows amortization of initial overhead
- Expected: Per-token time decreases with larger input prompts

**Subplot 3 (Bottom-Left):** Total Time vs Output Size
- Linear relationship expected (more tokens = more computation)
- Shows scaling behavior

**Subplot 4 (Bottom-Right):** Per-Token Time vs Output Size
- Should remain relatively constant
- Indicates stable per-token generation time

#### 8. **main() Function** (Lines 247-270)
Orchestrates the profiling workflow:
1. Load GPT-2 model
2. Setup tokenizer
3. Run input size experiments
4. Run output size experiments
5. Print summary statistics
6. Generate plots

## How to Run

### Requirements
```bash
pip install torch tiktoken matplotlib psutil numpy
```

### Execution
```bash
# From Part1_Profiling directory
python sample.py
```

### Output Files
- **Console Output:** Detailed measurements for each experiment
- **profiling_results.png:** 4-plot visualization showing inference scaling behavior

## Expected Observations and Conclusions

### Input Prompt Size Effects:
1. **Total Inference Time:** Increases slightly with larger prompts
   - First forward pass (computing all prompt tokens) takes longer
   - Subsequent token generations remain relatively constant per token

2. **Per-Token Time:** Decreases with larger input prompts
   - Initial forward pass overhead amortized over generated tokens
   - Smaller prompts have higher relative overhead

3. **Memory Usage:** Increases with larger input prompts
   - Must store prompt tokens and their representations
   - Peak memory often in first layer forward pass

### Output Size Effects:
1. **Total Inference Time:** Scales roughly linearly with output length
   - Each token generation requires full forward pass
   - Cost per token relatively constant

2. **Per-Token Time:** Remains relatively constant
   - Stable generation efficiency regardless of total length
   - Indicates O(n) scaling for n output tokens

3. **Memory Usage:** Increases linearly with output length
   - Growing sequence context stored during generation
   - Peak often at end of generation

### Key Conclusions:
1. **Quadratic Complexity in Prompt Processing:** Initial forward pass through prompt is O(n²) due to attention mechanism (where n = prompt length)
2. **Linear Cost of Generation:** Each generated token adds ~constant time cost
3. **Memory as Bottleneck:** Memory grows quadratically with sequence length
4. **Implication for Long Sequences:** Very long prompts become expensive to process; KV caching can help (addressed in Part 2)

## Extending the Analysis

### Optional Experiments:
1. **Compare Different Model Sizes:**
   - Test with 'gpt2-medium', 'gpt2-large', 'gpt2-xl'
   - Plot model size vs inference time

2. **Batch Processing:**
   - Generate with larger batch sizes
   - Observe GPU utilization and throughput

3. **Different Temperatures/Top-K:**
   - Measure sampling overhead
   - Compare softmax vs top-k distributions

4. **Measure Exact Flops:**
   - Use torch profiler for detailed breakdown
   - Analyze which operations dominate

## Technical Details

### Why Warmup?
- First GPU run includes kernel compilation overhead
- Warmup ensures measurements are representative of steady-state performance

### Why torch.cuda.synchronize()?
- GPU operations are asynchronous
- Synchronization ensures all GPU work is complete before timing stops
- Without it, timings may be inaccurate

### Memory Tracking Methods:
- **CUDA:** Uses `torch.cuda.memory_allocated()` - more accurate
- **CPU:** Uses `psutil` - monitors entire process memory

## Notes
- Profiling results vary with:
  - GPU model and load
  - System configuration
  - PyTorch version
  - CUDA version
- For reproducible results, run on same hardware without other processes
- Temperature and top_k values kept constant (0.8, 200) to isolate input/output effects
