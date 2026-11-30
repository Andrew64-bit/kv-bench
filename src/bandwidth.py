import csv
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch


def measure_bandwidth(n_bytes: int, repeats: int = 1000, device: str = "mps") -> float:
    if repeats < 2:
        raise ValueError("repeats must be >= 2 (the first run is discarded as warm-up)")
    
    """Return the measured copy bandwidth in GB/s (bytes moved = 2 * n_bytes)."""
    src = torch.empty(n_bytes, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)

    times = []
    for i in range(repeats):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        dst.copy_(src)
        torch.mps.synchronize()
        t1 = time.perf_counter() 
        if i > 0:          # skip warm-up
            times.append(t1 - t0)

    median_time = statistics.median(times)
    gbps = (2 * n_bytes) / median_time / 1e9
    return gbps

def main() -> None:
    n_bytes = 1 << 30                      # 1 GiB
    gbps = measure_bandwidth(n_bytes)
    print(f"{n_bytes / 1e9:.2f} GB tensor -> {gbps:.1f} GB/s")

    out = Path("results/bandwidth.csv")
    out.parent.mkdir(exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "n_bytes", "gb_per_s"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), n_bytes, f"{gbps:.2f}"])


if __name__ == "__main__":
    main()
