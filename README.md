# kv-bench

**LLM decode benchmarks on Apple Silicon: measured vs. roofline predictions.**

At small batch sizes, autoregressive decoding of large language models is
expected to be limited by memory bandwidth rather than compute: at every step the chip has to
stream all the model weights (and the KV cache of every sequence) from memory,
while doing very little arithmetic per byte. This repository measures how true
that is on a laptop GPU, and how far a simple roofline model gets in
predicting it.

The model is the roofline analysis of
[*How to Scale Your Model*, part 1, "All About Rooflines"](https://jax-ml.github.io/scaling-book/roofline/)
(Austin et al., 2025), applied to one decode step of Llama-3-8B.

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
| Peak FP16 FLOP/s | not published by Apple; left symbolic until measured here |
| Backend | PyTorch MPS |
| Software | macOS 26.6, Python 3.12, PyTorch 2.15 |

GPU memory is also a limit of the experiment. Of the 36 GB of unified memory,
PyTorch MPS can allocate about 30 GB (`torch.mps.recommended_max_memory()`
returns 30.15 GB, 28.08 GiB, on this machine): the weights take 16.1 GB in
memory (15.0 GB of which are read at every step, see below), so about 14 GB
are left for the KV cache and activations, which bounds the batch
size × context length combinations that can be measured.

**Why no FLOP/s figure.** Apple does not publish a FLOP/s rating for its GPUs.
The figures in third-party hardware databases (about 6.4 TFLOP/s FP32 for this
GPU, e.g. [cpu-monkey](https://www.cpu-monkey.com/en/igpu-apple_m3_pro_18_core))
are computed from ALU count × clock frequency, not measured, and say nothing
about what an FP16 matrix product reaches through MPS. No such figure is used
here: the compute throughput stays a symbol, $`\Phi`$, in every prediction
until `src/` contains a benchmark that measures it.

## Roofline model

A step of computation takes at least as long as its arithmetic and at least as
long as moving its bytes. Following the book,

```math
T_{\text{math}} = \frac{\text{FLOPs}}{\text{accelerator FLOP/s}},
\qquad
T_{\text{comms}} = \frac{\text{bytes}}{\text{bandwidth}},
\qquad
\max(T_{\text{math}}, T_{\text{comms}}) \le T \le T_{\text{math}} + T_{\text{comms}}.
```

The lower bound is reached when computation and memory traffic overlap
perfectly, the upper bound when they do not overlap at all; the two differ by
at most a factor of 2. A computation is compute-bound when
$`T_{\text{math}} > T_{\text{comms}}`$, that is when its arithmetic intensity
(FLOPs per byte moved) exceeds that of the accelerator:

```math
\frac{\text{FLOPs}}{\text{bytes}} > \frac{\text{accelerator FLOP/s}}{\text{bandwidth}}.
```

### Applied to one decode step

| Symbol | Meaning | Value for Llama-3-8B, FP16 |
|---|---|---|
| $`P`$ | parameters read per step | 7.50·10⁹ |
| $`b`$ | bytes per parameter | 2 |
| $`k`$ | KV-cache bytes per context token, per sequence | 131,072 (128 KiB) |
| $`a`$ | attention FLOPs per context token, per sequence | 524,288 |
| $`B`$ | batch size (sequences decoded together) | swept |
| $`L`$ | context length (tokens already in the KV cache) | swept, up to 8,192 |
| $`\beta`$ | memory bandwidth | 150 GB/s nominal, 131 GB/s measured (copy) |
| $`\Phi`$ | FP16 matmul throughput through MPS | unknown, to be measured |

The model constants follow from the architecture: $`n_{\text{layers}} = 32`$,
$`n_{\text{heads}} = 32`$ query heads, $`n_{\text{kv}} = 8`$ KV heads (grouped-query
attention), head dimension $`d_{\text{head}} = 128`$, vocabulary 128,256, hidden
size 4,096.


- $`P`$ is the 8.03·10⁹ parameters of the model minus the input embedding
  table (128,256 × 4,096 ≈ 0.53·10⁹). The table is not streamed: a step reads
  one row per sequence. The output projection (`lm_head`) is not tied to the
  embedding in Llama-3 and is read in full every step. Each of the $`P`$
  parameters takes part in one multiply and one add per sequence: $`2P`$
  FLOPs.
- $`k = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b`$
  $`= 2 \cdot 32 \cdot 8 \cdot 128 \cdot 2`$ bytes: keys and values, for every
  layer and KV head.
- $`a = 4 \cdot n_{\text{layers}} \cdot n_{\text{heads}} \cdot d_{\text{head}}`$
  $`= 4 \cdot 32 \cdot 32 \cdot 128`$ FLOPs: for every layer and query head, one
  dot product with the cached key (2 FLOPs per dimension) and one weighted
  accumulation of the cached value (2 FLOPs per dimension).

The weights are read once per step and shared by the whole batch. The KV cache
is not shared: each sequence reads its own. Both compute terms scale with the
batch. Writing $`T_{\text{comp}}`$ for the book's $`T_{\text{math}}`$ (with
accelerator FLOP/s $`= \Phi`$) and $`T_{\text{mem}}`$ for $`T_{\text{comms}}`$ (with
bandwidth $`= \beta`$):

```math
T_{\text{mem}}(B, L) = \frac{bP + B\,L\,k}{\beta},
\qquad
T_{\text{comp}}(B, L) = \frac{B\,(2P + aL)}{\Phi}.
```

One step produces $`B`$ tokens, so the roofline bound on total throughput is

```math
\text{tokens/s} \;\le\; \frac{B}{\max(T_{\text{mem}}, T_{\text{comp}})}
= \min\!\left( \frac{B\,\beta}{bP + B\,L\,k},\; \frac{\Phi}{2P + aL} \right).
```

What the model leaves out: bytes written (the new KV entries, the logits),
activations, normalization, softmax and sampling, and all framework overhead.
For the weights these are lower-order terms. For the KV cache they are not
guaranteed to be: the model counts one read of each cached byte, and an
implementation that expands the 8 KV heads to 32 before attention, or that
re-concatenates the cache at every step, moves several times $`L\,k`$ bytes.
The bound stays a bound; how far a real implementation sits from it is part of
what the measurements are meant to expose. $`\Phi`$ is also not a constant of the chip: the
throughput a matrix product reaches depends on its shape, so it will be
measured on the shapes a decode step actually runs.

### Crossover batch size

Setting $`T_{\text{comp}} = T_{\text{mem}}`$ and solving for $`B`$:

```math
B^\ast(L) = \frac{B_0}{1 - L / L^\ast},
\qquad
B_0 = \frac{b}{2} \cdot \frac{\Phi}{\beta},
\qquad
L^\ast = \frac{2P\,\beta}{k\,\Phi - a\,\beta}.
```

- **Short context** ($`L \to 0`$). A decode step moves $`bP`$ bytes for $`2PB`$
  FLOPs: its arithmetic intensity is $`2B/b`$ FLOPs per byte, which is just
  $`B`$ for FP16. It becomes compute-bound when that exceeds the intensity of
  the chip, $`\Phi/\beta`$, hence $`B_0`$. This is the same criterion the book
  derives for a matrix product (a batch above about 240 tokens on a TPU v5e;
  in decode each sequence contributes one token per step). Below
  $`B_0`$ the step takes about the same time whatever $`B`$ is, so total
  throughput grows in proportion to $`B`$; above it, throughput flattens at
  $`\Phi / 2P`$. $`P`$ cancels in $`B_0`$; the factor $`b/2`$ is bytes per
  parameter over FLOPs per parameter, so 1-byte weights would halve it.
- **Long context.** The KV term of $`T_{\text{mem}}`$ and all of
  $`T_{\text{comp}}`$ grow linearly with $`B`$, so batching cannot separate
  them. One more sequence adds $`(2P + aL)/\Phi`$ of compute time and
  $`Lk/\beta`$ of memory time; decode can become compute-bound only while the
  first is larger, that is while $`L < L^\ast`$. As $`L \to L^\ast`$ the
  crossover batch diverges, and **beyond $`L^\ast`$ decode is memory-bound at
  every batch size**: each added sequence costs more time in KV reads than in
  arithmetic. This is the regime where shrinking the KV cache (quantization,
  low-rank projection) is the only model-side way to cut the per-sequence cost
  at a given context length.
- **When $`L^\ast`$ exists.** Attention over the cache has an arithmetic
  intensity of its own, $`a/k = 4`$ FLOPs per byte (2 FLOPs per 2-byte
  element, times the 4 query heads that share each KV head). $`L^\ast`$ is
  finite only if the chip's intensity is above it, $`\Phi/\beta > a/k`$;
  otherwise the denominator is not positive and decode can become
  compute-bound at any context length.

All of this presumes $`B_0 > 1`$, that is $`\Phi/\beta > 2/b`$ (1 FLOP per byte
for FP16). On a chip below that, decode is compute-bound from batch 1.

## Predictions (written before measuring)

Llama-3-8B, FP16 weights. Predictions that depend only on memory bandwidth are
given as numbers; those that depend on $`\Phi`$ are given as formulas.

**From bandwidth alone.**

- **Weights read per step:** $`bP`$ = 2 × 7.50·10⁹ ≈ 15.0 GB.
- **KV cache:** 128 KiB per context token. At Llama-3-8B's maximum context
  (8,192 tokens) that is 1 GiB (1.07 GB) per sequence, about 1/14 of the
  weights; it would equal the weights only at about 115k tokens.
- **Throughput ceiling at batch 1:**

  ```math
  \text{tokens/s} \;\le\; \frac{\beta}{bP + L\,k}
  ```

  At the nominal 150 GB/s: **≤ ~10 tokens/s** at short context (15.0 GB per
  step, 0.100 s), **≤ ~9.3** at the maximum context (15.0 + 1.07 = 16.1 GB per step). This
  holds whatever $`\Phi`$ is, because $`T \ge T_{\text{mem}}`$ always. It is a
  ceiling, not an estimate: it assumes nominal bandwidth, zero compute time and
  zero framework overhead, so the measured value will be lower.

**Depending on $`\Phi`$** (formulas above, to be evaluated once it is
measured).

- Crossover batch at short context: $`B_0 = \Phi/\beta`$ for FP16.
- Throughput plateau above the crossover: $`\Phi / (2P + aL)`$ tokens/s.
- Context length beyond which decode stays memory-bound:
  $`L^\ast = 2P\beta / (k\Phi - a\beta)`$.

## Results

| Measurement | Predicted | Measured |
|---|---|---|
| Memory bandwidth $`\beta`$ (GB/s) | 150 (nominal) | ~131 |
| FP16 matmul throughput $`\Phi`$ (TFLOP/s) | none (no reliable figure) | _TBD_ |
| Decode, batch 1, short context (tokens/s) | ≤ 10 | _TBD_ |
| Crossover batch, short context | $`\Phi/\beta`$ | _TBD_ |
| Memory-bound context length | $`L^\ast`$ | _TBD_ |

Memory bandwidth: median of 15 runs in `results/bandwidth.csv` (130.9 GB/s;
14 runs between 128.6 and 131.4, one at 121.4), about 87% of the nominal
figure. Using it as $`\beta`$, the model gives **~8.7 tokens/s** at batch 1
and short context (15.0 GB / 131 GB/s ≈ 0.115 s per step) and **~8.1** at the
maximum context (16.1 GB per step). These two are estimates, not ceilings: the
measurement is a copy (read plus write), and a read-only stream of weights may
run faster. The hard ceiling remains the one from the nominal bandwidth.

With this $`\beta`$, the remaining predictions are functions of $`\Phi`$
alone. Writing $`\Phi_{\text{T}}`$ for $`\Phi`$ in TFLOP/s, at short context:

```math
B_0 \approx 7.6\,\Phi_{\text{T}},
\qquad
\frac{\Phi}{2P} \approx 67\,\Phi_{\text{T}}\ \text{tokens/s},
\qquad
L^\ast \approx \frac{15{,}000}{\Phi_{\text{T}} - 0.52}\ \text{tokens}.
```

$`L^\ast`$ exists only for $`\Phi_{\text{T}} > 0.52`$, and falls inside the
8,192-token context only for $`\Phi_{\text{T}} > 2.35`$; decode is memory-bound
at batch 1 for $`\Phi_{\text{T}} > 0.13`$.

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

## References

- J. Austin, S. Douglas, R. Frostig, A. Levskaya, C. Chen, S. Vikram,
  F. Lebron, P. Choy, V. Ramasesh, A. Webson, R. Pope.
  [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/),
  Google DeepMind, online, 2025. Part 1,
  ["All About Rooflines"](https://jax-ml.github.io/scaling-book/roofline/):
  the definitions of $`T_{\text{math}}`$, $`T_{\text{comms}}`$ and arithmetic
  intensity used here.

## License

MIT