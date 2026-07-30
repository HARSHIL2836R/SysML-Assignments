"""
mlp_pytorch.py  –  PyTorch nn.Module MLP forward-pass benchmark.

Architecture:
    Z = W2 · ReLU(W1 · X)   (no bias, matches the CUDA implementations)

Timing:
    CUDA events are used (same methodology as the CUDA programs) to
    measure only GPU kernel execution, averaged over NUM_MEASURE runs.

Usage:
    python mlp_pytorch.py > pytorch_results.csv
"""

import sys
import torch
import torch.nn as nn

# ── constants ──────────────────────────────────────────────────────────
B           = 32
N_LIST      = [32, 64, 128, 256, 512, 1024,
               2048, 4096, 8192, 16384, 32768]
NUM_WARMUP  = 5     # un-timed warmup passes (JIT compile, cache warm)
NUM_MEASURE = 20    # iterations that are averaged for the reported time


# ── model ──────────────────────────────────────────────────────────────
class MLP(nn.Module):
    """Two FC layers with ReLU, no bias – mirrors the CUDA forward pass."""

    def __init__(self, N: int) -> None:
        super().__init__()
        self.fc1  = nn.Linear(N, N, bias=False)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(N, N, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


# ── benchmark ──────────────────────────────────────────────────────────
def benchmark(N: int, device: torch.device) -> float:
    """Return mean forward-pass kernel time in ms."""
    model = MLP(N).to(device=device, dtype=torch.float32)
    model.eval()

    x = torch.randn(B, N, device=device, dtype=torch.float32)

    # Warmup – ensure CUDA kernels are compiled / cached
    with torch.no_grad():
        for _ in range(NUM_WARMUP):
            _ = model(x)
    torch.cuda.synchronize()

    # Timed measurement using CUDA events (GPU-side clock, same as CUDA code)
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_stop  = torch.cuda.Event(enable_timing=True)
    total_ms = 0.0

    with torch.no_grad():
        for _ in range(NUM_MEASURE):
            ev_start.record()
            _ = model(x)
            ev_stop.record()
            torch.cuda.synchronize()
            total_ms += ev_start.elapsed_time(ev_stop)

    return total_ms / NUM_MEASURE


# ── entry point ────────────────────────────────────────────────────────
def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available.", file=sys.stderr)
        sys.exit(1)

    device = torch.device("cuda")
    print("N,time_ms")

    for N in N_LIST:
        try:
            ms = benchmark(N, device)
            print(f"{N},{ms:.4f}")
            sys.stdout.flush()
        except torch.cuda.OutOfMemoryError:
            print(f"# N={N}: out of memory – skipping", file=sys.stderr)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
