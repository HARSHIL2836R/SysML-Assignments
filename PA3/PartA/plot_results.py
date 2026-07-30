"""
plot_results.py  –  Overlay timing curves for all three implementations.

Expected CSV files in the same directory:
    batched_results.csv   (from ./mlp_batched)
    streams_results.csv   (from ./mlp_streams)
    pytorch_results.csv   (from python mlp_pytorch.py)

Output:
    mlp_timing.png

Usage:
    python plot_results.py
"""

import csv
import os
import sys
import matplotlib.pyplot as plt


def load_csv(path: str):
    """Read a two-column CSV (N, time_ms) skipping comment rows."""
    Ns, times = [], []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                Ns.append(int(row["N"]))
                times.append(float(row["time_ms"]))
            except (KeyError, ValueError):
                pass
    return Ns, times


def main():
    datasets = {
        "Batched (no streams)":  "batched_results.csv",
        "Streaming (4 streams)": "streams_results.csv",
        "PyTorch (nn.Module)":   "pytorch_results.csv",
    }

    plt.figure(figsize=(9, 5))
    found_any = False

    for label, fname in datasets.items():
        if not os.path.isfile(fname):
            print(f"WARNING: {fname} not found – skipping.", file=sys.stderr)
            continue
        Ns, times = load_csv(fname)
        if Ns:
            plt.plot(Ns, times, marker="o", label=label)
            found_any = True

    if not found_any:
        print("No CSV files found.  Run the benchmarks first.", file=sys.stderr)
        sys.exit(1)

    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xlabel("Hidden dimension N")
    plt.ylabel("GPU kernel time (ms)")
    plt.title(f"MLP Forward Pass – Kernel Time vs N  (B=32)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("mlp_timing.png", dpi=150)
    print("Plot saved to  mlp_timing.png")
    plt.show()


if __name__ == "__main__":
    main()
