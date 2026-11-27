# kv-bench

**LLM decode benchmarks on Apple Silicon: measured vs. roofline predictions.**

At small batch sizes, autoregressive decoding of large language models is
limited by memory bandwidth rather than compute: at every step the chip has to
stream all the model weights (and the KV cache of every sequence) from memory,
while doing very little arithmetic per byte. This repository measures how true
that is on a laptop GPU, and how far a simple roofline model gets in
predicting it.

It is the practical companion to my work on low-rank KV-cache compression:
my MSc thesis (Politecnico di Torino) and the co-authored paper
[*Don't be so Stief! Learning KV Cache low-rank approximation over the Stiefel manifold*](https://arxiv.org/abs/2601.21686)
(arXiv:2601.21686). Compressing K and V reduces bytes exactly where batching
does not help, because each sequence reads its own KV cache.

## Questions

1. What memory bandwidth and FLOP/s does the chip actually reach, compared to
   its nominal specs?
2. How close does decode throughput (tokens/s) get to the roofline bound, as a
   function of batch size and context length?
3. At which batch size does decode stop being memory-bound?
4. When does the KV cache, rather than the weights, dominate the bytes read per
   step, and how much do KV-cache quantization and low-rank projection help
   there?

## Hardware

| | |
|---|---|
| Machine | MacBook Pro, Apple M3 Pro (18-core GPU) |
| Unified memory | 36 GB |
| Nominal memory bandwidth | 150 GB/s (Apple spec) |
| Peak FP16 FLOP/s | not listed in Apple's specs, measured here |
| Backend | PyTorch MPS |

## Predictions (written before measuring)

Model: Llama-3-8B (32 layers, 32 query heads, 8 KV heads, head dim 128),
2-byte weights (BF16/FP16), short context.

- **Weights read per decode step:** ~8.0·10⁹ parameters × 2 bytes ≈ 16 GB.
- **Upper bound at batch 1:** 16 GB / 150 GB/s ≈ 0.107 s per step, so
  **≤ ~9 tokens/s**. Measured bandwidth is typically below the nominal
  figure, so the real value should be lower.
- **KV cache:** 2 (K, V) × 32 layers × 8 KV heads × 128 dims × 2 bytes
  = 128 KiB per token. At Llama-3-8B's maximum context (8,192 tokens) that is
  1 GiB, about 1/16 of the weights; it would equal the weights only at about
  120k tokens.
- **Memory-bound up to:** batch ≈ peak FLOP/s / bandwidth. With an assumed
  ~6 TFLOP/s, that gives **B ≈ 40**. To be recomputed with measured numbers.

## Results

| Measurement | Predicted | Measured |
|---|---|---|
| Memory bandwidth (GB/s) | 150 (nominal) | _TBD_ |
| FP16 matmul throughput (TFLOP/s) | ~6 (assumed) | _TBD_ |
| Llama-3-8B decode, batch 1 (tokens/s) | ≤ 9 | _TBD_ |
| Memory-bound / compute-bound crossover (batch) | ~40 | _TBD_ |

## Roadmap

- [ ] Memory bandwidth (`src/bandwidth.py`)
- [ ] FP16 matmul throughput
- [ ] Decode throughput, time to first token and memory vs. batch size and context length
- [ ] Roofline model vs. measurements
- [ ] KV-cache quantization
- [ ] Low-rank KV projection (SVD baseline, then a learned projection)
- [ ] Results, plots and limitations

## Repository layout

```
src/        benchmark scripts
tests/      sanity checks
notebooks/  analysis and plots
results/    raw measurements (CSV)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch pytest
```

## Usage

Run from the repository root:

```bash
python -m src.bandwidth      # writes results/bandwidth.csv
pytest tests/
```

## Methodology notes

- MPS runs asynchronously: every timing calls `torch.mps.synchronize()` before
  reading the clock.
- Each measurement is repeated, and the first (warm-up) run is discarded.

## License

MIT