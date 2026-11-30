# kv-bench

**LLM decode benchmarks on Apple Silicon: measured vs. roofline predictions.**

At small batch sizes, autoregressive decoding of large language models is
limited by memory bandwidth rather than compute: at every step the chip has to
stream all the model weights (and the KV cache of every sequence) from memory,
while doing very little arithmetic per byte. This repository measures how true
that is on a laptop GPU, and how far a simple roofline model gets in
predicting it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/llama3-decode-step-dark.png">
  <img alt="Llama-3-8B decode step: weights are read once per batch, the KV cache once per sequence" src="docs/llama3-decode-step-light.png">
</picture>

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
| Software | macOS 26.6, Python 3.12, PyTorch 2.15 |

GPU memory is also a limit of the experiment. Of the 36 GB of unified memory,
PyTorch MPS can allocate about 30 GB (`torch.mps.recommended_max_memory()`
returns 30.15 GB, 28.08 GiB, on this machine): the weights take ~16 GB, so
about 14 GB are left for the KV cache and activations, which bounds the batch
size × context length combinations that can be measured.

## Predictions (written before measuring)

Model: Llama-3-8B (32 layers, 32 query heads, 8 KV heads, head dim 128),
2-byte weights (FP16), short context.

- **Weights read per decode step:** ~8.0·10⁹ parameters × 2 bytes ≈ 16 GB.
  This slightly overestimates: the input embedding table (128,256 × 4,096
  ≈ 0.53·10⁹ parameters, ~1 GB) is not streamed, only one row per token is
  read, so the bytes actually read are closer to 15 GB. The output
  projection (`lm_head`) is not tied to the embedding in Llama-3 and is read
  in full every step.
- **Upper bound at batch 1:** ~15 GB / 150 GB/s ≈ 0.100 s per step, so
  **≤ ~10 tokens/s**. Measured bandwidth is typically below the nominal
  figure, so the real value should be lower.
- **KV cache:** 2 (K, V) × 32 layers × 8 KV heads × 128 dims × 2 bytes
  = 128 KiB per token. At Llama-3-8B's maximum context (8,192 tokens) that is
  1 GiB (1.07 GB), about 1/15 of the weights; it would equal the weights only
  at about 120k tokens.
- **Memory-bound up to:** a step costs about 2 FLOPs per parameter per
  sequence and reads 2 bytes per parameter once, whatever the batch. Compute
  time (B × 2P / FLOP/s) equals memory time (2P / bandwidth) at
  batch ≈ peak FLOP/s / bandwidth; the two factors of 2 cancel only because
  the weights are 2 bytes each. With an assumed ~6 TFLOP/s (a rough guess,
  not an Apple figure), that gives **B ≈ 40**. To be recomputed with measured
  numbers. This holds only at short context, where the KV cache is
  negligible; see
  [Crossover as a function of context length](#crossover-as-a-function-of-context-length).

## Results

| Measurement | Predicted | Measured |
|---|---|---|
| Memory bandwidth (GB/s) | 150 (nominal) | ~131 |
| FP16 matmul throughput (TFLOP/s) | ~6 (assumed) | _TBD_ |
| Llama-3-8B decode, batch 1 (tokens/s) | ≤ 10 | _TBD_ |
| Memory-bound / compute-bound crossover (batch, short context) | ~40 | _TBD_ |

Memory bandwidth: median of 15 runs in `results/bandwidth.csv` (130.9 GB/s;
14 runs between 128.6 and 131.4, one at 121.4), about 87% of the nominal
figure. With the measured bandwidth the predictions become
**≤ ~8.7 tokens/s** at batch 1 (15 GB / 131 GB/s ≈ 0.115 s per step) and a
crossover at **B ≈ 46** at short context, still with the assumed 6 TFLOP/s.

### Crossover as a function of context length

B ≈ 40–46 holds only at short context. The weights are read once per step
and shared by the whole batch, which is why batching helps: their memory time
is fixed while compute time grows with B. The KV cache is not shared. Each
sequence reads its own, so with context length L the two times per step are

- memory: (W + B · L · k) / bandwidth, with W ≈ 15 GB of weights and
  k = 128 KiB of KV cache per token;
- compute: B · C / FLOP/s, with C ≈ 2 FLOPs per parameter ≈ 1.6·10¹⁰ FLOPs
  per sequence.

Both the KV term and the compute term grow linearly with B, so batching
cannot separate them. Decode becomes compute-bound only if one more sequence
adds more compute time than memory time, that is if C / FLOP/s > L · k /
bandwidth, or

L < L\* = C · bandwidth / (FLOP/s · k).

With the measured 131 GB/s and the assumed 6 TFLOP/s, one sequence costs
about 2.7 ms of compute and about 1.0 µs of KV reads per context token, so
**L\* ≈ 2.7k tokens** (about 3k with the nominal 150 GB/s). Below L\* the
crossover moves to larger batches, B(L) = B₀ / (1 − L / L\*) with B₀ ≈ 46:
about 74 at 1k tokens and about 185 at 2k. **Beyond about 2.7k tokens decode
never becomes compute-bound, at any batch size**: every added sequence costs
more time in KV reads than in arithmetic. This is the regime where shrinking
the KV cache (quantization, low-rank projection) is the only way to cut the
per-sequence cost. Like B₀, L\* scales with the assumed FLOP/s and will be
recomputed once the matmul throughput is measured.

## Roadmap

- [x] Memory bandwidth (`src/bandwidth.py`)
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
results/    raw measurements (CSV)
```

A `notebooks/` folder for analysis and plots is planned and not yet in the
repository.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch pytest
```

Tested with Python 3.12, PyTorch 2.15 and pytest 9.2 on macOS 26.6. The
decode benchmarks (not yet in the repository) will also need `transformers`
and access to the gated Llama-3-8B weights on Hugging Face.

## Usage

Run from the repository root:

```bash
python -m src.bandwidth      # appends a row to results/bandwidth.csv
python -m pytest tests/      # "python -m" puts the root on the import path
```

## Methodology notes

- MPS runs asynchronously: every timing calls `torch.mps.synchronize()` before
  reading the clock.
- Memory bandwidth is measured as a GPU copy of a 1 GiB tensor
  (`dst.copy_(src)`), counting 2 × 2³⁰ bytes of traffic per copy (one read,
  one write), reported in GB/s (10⁹ B/s). Each run makes 1,000 copies,
  discards the first as warm-up and records the median of the other 999;
  `results/bandwidth.csv` has one row per run, and the reported value is the
  median of the 15 runs. It is a copy bandwidth, so it is comparable to the
  nominal 150 GB/s only as an order of magnitude check, not as a read-only
  figure.

## License

MIT