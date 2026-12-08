<div align="center">

# LLM Roofline Analyzer

**LLM inference performance modeling**

<p>
  <a href="README.zh-CN.md">简体中文</a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-4f8ef7.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-stable-dea584.svg?logo=rust)](https://www.rust-lang.org)
[![WebAssembly](https://img.shields.io/badge/WASM-no%20backend-654ff0.svg)](https://webassembly.org)
[![Leptos](https://img.shields.io/badge/UI-Leptos%200.8-ff8f17.svg)](https://leptos.dev)
[![GenZ parity](https://img.shields.io/badge/GenZ%20parity-max%200.01%25-3aa89b.svg)](#accuracy--genz-parity)

<img src="docs/images/screenshot.png" alt="LLM Roofline Analyzer screenshot" width="880">

*Given a model, a chip and a parallel strategy — TTFT, TPOT, throughput, memory,
and a roofline view of where the time goes. Recomputed on every change, in microseconds,
with zero servers involved.*

</div>

---

## Contents

- [Why](#why) · [Features](#features) · [Architecture](#architecture)
- [How it works](#how-it-works) · [Accuracy](#accuracy--genz-parity)
- [Built-in catalog](#built-in-catalog) · [Precision](#precision) · [Presets](#presets)
- [Modeling assumptions](#modeling-assumptions) · [Getting started](#getting-started)
- [Limitations](#honest-limitations) · [FAQ](#faq) · [Roadmap](#roadmap)
- [Contributing](#contributing) · [License](#license--acknowledgements)

## Why

Answering "how fast would Llama-3.1-70B serve on 8× Ascend 910C?" should not require
a cluster, a profiler, or a week. [GenZ/ECHELON](https://github.com/astra-sim/GenZ-LLM-Analyzer)
(Georgia Tech, ICCAD'26) proved that an **analytical** roofline model — no simulation, no
kernels — can predict batched LLM inference latency within a few percent of real hardware.
This project ports that modeling core to **pure Rust** and ships it as a static web app:
every parameter is a signal, every change recomputes the whole model in microseconds,
and nothing ever leaves your browser.

Two crates, no framework between them and the math:

- `crates/analyzer` — the modeling core. **Zero dependencies.** Pure functions over
  `ModelConfig` × `NpuSpec` × `Analysis` → `Report`. Runs and tests on the host.
- `crates/web` — a Leptos 0.8 CSR app that renders it. Ships as **≈500 KB** of WASM.

## Features

- **Headline metrics** — TTFT, TPOT (per-token decode latency), decode throughput,
  memory per card (weights / KV / recurrent-state split, OOM detection against capacity).
- **Roofline chart** (log-log) — operator intensity (FLOP per **off-chip** byte) vs.
  attained throughput; every operator plotted as a bubble sized by its latency, colored
  by prefill/decode phase, against the roof for its compute precision on the selected chip.
  Mixed-precision experts have a separately labeled roof. On-chip traffic is excluded from the intensity, so no bubble floats above
  the off-chip roof.
- **Per-operator breakdown** — dual-panel stacked bars with independent scales
  (prefill and decode differ by orders of magnitude), plus a collapsible table of
  MACs / bytes / latency / bound-type per operator.
- **KV growth curve** — per-card demand (weights + KV, plus the fixed recurrent
  state of hybrid models) across context lengths, with the capacity line and an
  over-capacity region marked in red.
- **Hybrid attention (Gated DeltaNet + attention)** — Qwen3.8-27B is modeled layer
  by layer: KV cache only for its 16 full-attention layers, a fixed fp32 recurrent
  state for its 48 GDN layers, and `GDN in / core / out` as operators in every chart.
- **Full what-if editing** — any model architecture, any hardware spec, any
  precision (fp32 → int2), TP 1 / 2 / 4 / 8. Built-in tables never get polluted by
  your edits.
- **MoE, sparse attention, gated residual** — Qwen4-35B-A3B is modeled block by
  block: 256 routed experts with top-8 (a decode step reads only the experts it
  actually hits) plus a shared expert, a 2048-token sparse-attention budget with
  its indexer, hyper-connection mixers as their own operator category, and the
  20B n-gram table counted as host memory rather than accelerator memory.
- **MLA + DSA** — GLM-5.3 (743.4 B parameters, 40.3 B read per token) is modeled
  with multi-head latent attention in its weight-absorbed form: the KV cache is a
  single 576-element latent per layer per token and is **replicated** on every TP
  rank; the DeepSeek Sparse Attention indexer (top-2048) runs on 21 of the 78
  layers and the other 57 reuse its selection; 3 dense FFN layers precede 75 MoE
  layers.
- **KDA + NoPE-MLA hybrid (GLM-5.3-Flash)** — the 45-layer model is modeled layer
  by layer: 34 Kimi Delta Attention layers (the gated delta rule with low-rank
  gates, a fixed fp32 recurrent state of 140.8 MiB per sequence), 11 MLA layers
  without RoPE whose KV cache is a single 512-element latent plus a key-pool
  indexer entry (16.5 KiB per token in total), manifold-constrained
  hyper-connections as their own operator, and 288 routed experts with top-8.
- **CED + CSA2 + Engram (DeepSeek-V4.1-Flash)** — the 40-layer causal
  encoder–decoder (20 encoder + 20 decoder layers) is modeled layer by layer:
  prefill runs only the encoder and the decoder layers replay the last 128 prompt
  tokens; attention reads a 128-token sliding window plus 512 compressed entries
  chosen by a hierarchical indexer (4 layers produce the shared compressed KV, 8
  run the indexer, 4 of those only score a 16,384-entry candidate pool); the KV
  cache is **pinned to the checkpoint's FP4 format** — 890 B per token, the
  paper's figure — as are the 384 MXFP4 routed experts (top-6); the 196.6B-entry
  Engram table (188.8 GiB) is host memory.
- **One-click presets** — eighteen realistic deployment shapes (70B on 8×H100, 405B on
  8×B100, Qwen3.8-27B hybrid attention, Qwen4-35B-A3B MoE, GLM-5.3 on 8×GH200,
  GLM-5.3-Flash on 8×H100, DeepSeek-V4.1-Flash on 8×H100, int4 quantization, 32K
  long context, batch 64, …) in a single click.
- **Copy a summary** — one button turns the current configuration and its metrics into
  plain text you can paste into an issue or a chat window.
- **Instant everything** — no requests, no loading states; the model rebuilds in
  microseconds on every change (sliders and selects immediately, number fields when
  you leave them or press Enter).

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ crates/analyzer — zero-dependency modeling core (pure Rust)          │
│                                                                      │
│   model.rs      operator graph: ModelConfig → prefill_ops/decode_ops │
│   roofline.rs   per-operator cost  T = max(C/(FLOPS·eff), M/(BW·eff))│
│   comm.rs       ring AllReduce / AllGather                          │
│   analyze.rs    aggregation → Report (TTFT/TPOT/throughput/memory)    │
│   units.rs      unit system + precision multipliers (single source)  │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │  crates/web — Leptos 0.8 CSR
┌────────────────────────────────┴─────────────────────────────────────┐
│   state.rs      global signals (model / system / scale / bits / TP)  │
│   panels.rs     top bar + sidebar controls    presets.rs  1-click    │
│   charts/*.rs   ECharts options (roofline / breakdown / KV growth)   │
│   summary.rs    text summary   clipboard.rs  clipboard (wasm FFI)    │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │  trunk build --release
┌────────────────────────────────┴─────────────────────────────────────┐
│   crates/web/dist/ — index.html + wasm (≈500 KB) + js + css + fonts   │
│   Pure static files: deploy anywhere, compute in the browser.        │
└──────────────────────────────────────────────────────────────────────┘


### Two analyzers in one repository

The web app above runs on `crates/analyzer` only. Since 2026-12-08 the repository also
carries a second, independent engine merged in from
[LLM-Analyzer](https://github.com/zhangzhaoju/LLM-Analyzer): a command-line tool (`genz`,
root crate, `src/`) with a JSON API, a PyO3 extension (`bindings/`), a Python package
that keeps GenZ's import paths and pandas tables (`python/`), a Streamlit front end
(`Website/`), notebooks, and adapters for ASTRA-sim / SCALE-Sim / AIConfigurator /
CUDA. Its core (`crates/genz-core`) is a Rust reimplementation of the whole GenZ
 analyzer — 88 models (MHA / GQA / SWA / MoE / Mamba), DP / CP / EP / PP grouping,
prefill–decode disaggregation, MTP, parallelism search — and it does **not** share
code with `crates/analyzer`. The two agree on the models they have in common (TTFT to
1e-7, TPOT within 0.06%, identical weights and KV; see
`docs/plans/2026-12-08-upstream-crosscheck.md`).

```bash
cargo build --release -p llm-analyzer          # → target/release/genz
./target/release/genz --json '{"model":"meta-llama/Llama-3.1-8B","stage":"prefill","system_name":"H100_GPU","input_tokens":2048,"Bb":1,"tensor_parallel":1}'
```

Its own README is kept verbatim at [`docs/llm-analyzer.md`](docs/llm-analyzer.md) and its
validation method at [`VALIDATION.md`](VALIDATION.md). The web app stays the primary
interface; the CLI is the route to the features the web app does not model (PD
disaggregation, speculative decoding, expert / pipeline / data parallelism).
```

Data flow, end to end:

```text
ModelConfig + NpuSpec + Analysis
          │
          ▼
  prefill_ops / decode_ops        expand to an operator sequence (TP-sharded)
          │
          ▼
  roofline::cost(op)  +  comm::sync_time_s(op)
          │        T = max(t_compute, t_memory, t_comm)
          ▼
  accumulate()                    aggregate by (operator name, phase)
          │
          ▼
  Report { ttft_ms, tpot_ms, decode_throughput_tps, weight_bytes, kv_bytes,
           kv_bytes_per_seq, state_bytes, state_bytes_per_seq, active_weight_bytes,
           host_weight_bytes, total_bytes, mem_size_bytes, fits_in_memory, per_op[] }
          │
          ├──▶ fmt::*           → metric cards
          ├──▶ charts/roofline  → log-log scatter against the roof
          ├──▶ charts/breakdown → dual-panel stacked bars
          └──▶ charts/kv_growth → per-card memory curve
```

## How it works

Each operator of a sharded transformer layer is costed with a derated roofline:

```text
t_compute = MACs × C_mult / (FLOPS/2) / eff_compute
t_memory  = Σ bytes(a, w, o) / BW(on-chip if resident, else off-chip) / eff_mem
t_comm    = ring collective time / eff_comm          (Sync ops only)

T_op = max(t_compute, t_memory, t_comm)

AllReduce (ring) = 5µs + 2(N−1)·latency + 2(N−1)·(M/N)/icn_bw
```

`FLOPS/2` converts peak FLOP/s to peak MAC/s (one MAC is one multiply plus one add),
and `C_mult` is the precision multiplier from the table below.

- Prefill expands to GEMM shapes (compute-bound); decode to GEMV shapes
  (bandwidth-bound) reading KV at the full `input + output` context.
- Precision enters twice — compute multipliers (bf16 = 1, fp8 = 0.5, int4 = 0.25)
  raise the roof; memory multipliers (2B / 1B / 0.5B per element) shrink the traffic.
- Unit conventions (GenZ uses binary prefixes for bandwidth/capacity but SI for
  FLOPS) are centralized in one module, so SI/binary mix-ups cannot happen.
- Every operator carries a **category** assigned once at construction
  (`Embedding` / `QKVO` / `Attention` / `FFN` / `Comm`), so the charts never have to
  guess from operator names.

Full derivation and design notes: [`docs/plans/`](docs/plans/).

## Accuracy — GenZ parity

The modeling core (roofline costing, ring AllReduce/AllGather, precision multipliers,
TP-sharded operator graphs) is a faithful port of GenZ. **28 golden cases** generated by
running the real GenZ toolchain are checked on every `cargo test`:

```text
parity: 28 cases, max rel err ttft=0.0000 tpot=0.0001 weights=0.0000 kv=0.0000
```

That line is printed by the test itself — run `cargo test -p analyzer --test parity --
--nocapture` to see it.

Sub-byte precisions need their own rows: `bf16`/`fp8` alone cannot catch a truncation
bug, because their per-element byte counts are whole numbers, while `int4` is 0.5 B
and `int2` is 0.25 B. On top of the `int4` rows in the fixture set, a dedicated test
pins one `int4` case to **live GenZ output** at full precision:

```text
GenZ   Latency 28.116893275897436 ms   Weights 3578.5 MiB   KV 72.0 MiB
Rust   Latency 28.116893275897429 ms   Weights 3829.0 MiB   KV 72.0 MiB
                                          (= GenZ + 250.5 MiB untied lm_head)
```

Regenerate the fixtures yourself (needs the GenZ package installed):

```bash
# one command: regenerate → run parity → sync the numbers in both READMEs → full verification
GENZ_PYTHON=/path/to/venv/bin/python python3 tools/refresh_parity.py
```

**The hybrid-attention, MoE and MLA models are outside this set.** GenZ has neither a
linear-attention, an expert nor a latent-attention operator, so Qwen3.8-27B,
Qwen4-35B-A3B, GLM-5.3, GLM-5.3-Flash and DeepSeek-V4.1-Flash have no GenZ parity;
their formulas are pinned by closed-form unit tests instead (parameter counts
26,893,352,960, 35,033,268,224, 743,375,831,040, 313,322,766,336 and 551,880,228,864
against the official `config.json` and the
safetensors shapes, KV / state / expert-traffic bytes equal to the per-operator sums,
the number of experts a decode step hits, the sparse-attention window cap, the layers
that run the DSA indexer, the key-pool reads of the indexer, the KV bytes per token
under the pinned FP4 format). See
[Modeling assumptions](#modeling-assumptions).

`tools/gen_parity.py` does the generation alone; `tools/refresh_parity.py` wraps it and
also refreshes the numbers quoted in this section, so the docs cannot drift away from
the fixtures.

The generator's matrix covers `bf16`, `fp8`, `int8`, `int4` and `fp32`. The
checked-in fixture set holds all 28 of those cases (bf16×21, fp8×1, int8×1,
int4×4, fp32×1), so the sub-byte rows are checked by the automated suite as well,
on top of the dedicated `int4` golden above. Re-run `tools/refresh_parity.py` to
regenerate the fixtures and re-sync the numbers quoted in this section.

## Built-in catalog

**10 dense/GQA models + 2 hybrid models** (Qwen3.8-27B, Qwen4-35B-A3B) **+ 1 MLA/DSA
model** (GLM-5.3) **+ 1 model that combines most of them** (GLM-5.3-Flash: KDA linear
attention + NoPE MLA/DSA + MoE + mHC residual) **+ 1 CED / CSA2 / Engram model**
(DeepSeek-V4.1-Flash: encoder–decoder + compressed sparse attention + n-gram memory
+ MoE) — plus fully custom architectures via the editor:

| Model | Params¹ | Layers | Hidden | Attn H/KV | FFN | KV² |
|---|---:|---:|---:|---:|---:|---:|
| **Meta · Llama** | | | | | | |
| Llama 3.1 8B | 8.0 B | 32 | 4096 | 32 / 8 | 14336 | 128 KiB |
| Llama 3.1 70B | 70.6 B | 80 | 8192 | 64 / 8 | 28672 | 320 KiB |
| Llama 3.1 405B | 405.8 B | 126 | 16384 | 128 / 8 | 53248 | 504 KiB |
| Llama 3.2 1B | 1.5 B | 16 | 2048 | 32 / 8 | 8192 | 32 KiB |
| Llama 3.2 3B | 3.6 B | 28 | 3072 | 24 / 8 | 8192 | 112 KiB |
| Llama 2 7B (MHA) | 6.7 B | 32 | 4096 | 32 / 32 | 11008 | 512 KiB |
| **Mistral** | | | | | | |
| Mistral 7B | 7.2 B | 32 | 4096 | 32 / 8 | 14336 | 128 KiB |
| **Alibaba · Qwen 2.5** | | | | | | |
| Qwen 2.5 7B | 7.6 B | 28 | 3584 | 28 / 4 | 18944 | 56 KiB |
| Qwen 2.5 14B | 14.8 B | 48 | 5120 | 40 / 8 | 13824 | 192 KiB |
| Qwen 2.5 32B | 32.8 B | 64 | 5120 | 40 / 8 | 27648 | 256 KiB |
| **Alibaba · Qwen 3.8** | | | | | | |
| Qwen 3.8 27B (hybrid)³ | 26.9 B | 64 (48 GDN + 16 attn) | 5120 | 24 / 4 | 17408 | 64 KiB |
| **Alibaba · Qwen 4** | | | | | | |
| Qwen 4 35B-A3B (MoE)⁴ | 35.0 B | 40 (30 GDN + 10 sparse attn) | 2048 | 16 / 2 | MoE 256 × 8 + 1 · 512 | 20.6 KiB |
| **Z.ai · GLM** | | | | | | |
| GLM-5.3 (MLA · DSA · MoE)⁵ | 743.4 B | 78 (3 dense + 75 MoE) | 6144 | 64 / MLA | MoE 256 × 8 + 1 · 2048 | 93 KiB |
| GLM-5.3-Flash (KDA · MLA · DSA · MoE)⁶ | 313.3 B | 45 (3 dense + 42 MoE) | 4096 | 64 / MLA | MoE 288 × 8 + 1 · 2048 | 16.5 KiB |
| **DeepSeek** | | | | | | |
| DeepSeek-V4.1-Flash (CED · CSA2 · MLA · MoE)⁷ | 551.9 B | 40 (20 enc + 20 dec) | 5120 | 64 / MLA | MoE 384 × 6 + 1 · 2304 | 890 B |

¹ Untied-lm_head counting (embedding + head), matching the in-app numbers.
² KV cache per token at bf16 — K and V over the **full-attention layers**, before TP
   sharding (all layers for the dense/GQA models; 16 of 64 for Qwen3.8-27B; 10 of 40
   for Qwen4-35B-A3B, plus its indexer keys; one latent vector per layer for the
   MLA model GLM-5.3, plus its indexer keys; one latent vector plus one key-pool
   entry per layer for GLM-5.3-Flash; DeepSeek-V4.1-Flash is **pinned** to its
   checkpoint's FP4 format — 890 B at every selected precision, see ⁷).
   (Llama-3.1-8B: 128 KiB/token × 2304 tokens = 288 MiB, exactly the per-card
   figure the GenZ parity fixtures report.)
³ Hybrid attention (`model_type = qwen3_5`): 48 Gated DeltaNet layers
   (16 key heads × 128, 48 value heads × 128, conv kernel 4) + 16 gated
   full-attention layers, one every 4 layers. The GDN layers keep a **fixed**
   fp32 state of 146.8 MiB per sequence (144 MiB state matrices + 2.8 MiB conv
   windows) that does not grow with context — the memory readout shows it as
   its own segment. Vision tower and MTP draft head are not modeled; no GenZ parity.
⁴ Qwen4-35B-A3B (`model_type = qwen4_moe`): every layer's FFN is a MoE — 256 routed
   experts (top-8, intermediate 512) plus one shared expert; the 10 full-attention
   layers are *sparse* (each query attends to at most 2048 tokens chosen by a
   lightning indexer); 4-branch gated residual. "3B activated" ≈ the weights a
   decode step reads (`active_weight_bytes`). The 20.5B n-gram embedding table lives
   in **host memory** (official statement: no accelerator memory overhead) and is
   reported separately; the 2B MTP head and the vision tower are not modeled.
   KV/token includes the indexer's compressed keys (32 elements per layer).
   Deployment knobs that change these numbers: SGLang can keep the n-gram table **on
   the GPU** (`--no-ple-offload-embedding`: +38.1 GiB at bf16) and keeps the GDN
   state in bf16 (`--mamba-ssm-dtype bfloat16`: 30.7 MiB/seq instead of 61.4).
⁵ GLM-5.3 (`model_type = glm_moe_dsa`): every layer uses **MLA** (Q rank 2048,
   KV rank 512 + 64 RoPE, 64 heads with 192 + 256 dims) in its weight-absorbed
   form, so the KV cache holds one 576-element latent per layer per token and is
   **replicated** on every TP rank — it does not shrink with TP. **DSA**: a
   lightning indexer (32 heads × 128) scores every token and keeps the top-2048;
   only 21 of the 78 layers run it (layers 0–2, then every 4th), the other 57
   reuse the previous selection. The first 3 layers have a dense FFN, the other
   75 a MoE (256 routed experts top-8 + 1 shared, intermediate 2048). "40B
   activated" ≈ the weights a decode step reads (`active_weight_bytes`). Norms and
   the ≈ 9.95 B MTP layer are not modeled; the checkpoint's FP8 block scales add
   0.024 %. KV/token includes the indexer keys of those 21 layers (128 elements
   each). SGLang keeps this model's KV cache in fp8 on Blackwell and bf16 on
   Hopper; this tool uses the selected model precision.
⁶ GLM-5.3-Flash (`model_type = glm5_next`): 45 layers alternate 3 **KDA** (Kimi Delta
   Attention: 64 key heads × 128, 64 value heads × 128, conv kernel 4, gates through
   rank-128 projections) with 1 **MLA + DSA** layer (layers 3, 7, …, 43). The MLA is
   **NoPE** (Q rank 1536, KV rank 512, no RoPE part, 64 heads with 256 + 256 dims),
   so the KV cache is one 512-element latent per layer per token. Each of the 11
   sparse layers has its own key-pool indexer (32 heads × 128): it caches a key and a
   pooling gate per token (256 elements) and scores one pooled key per 4 tokens,
   keeping the top-2048 tokens. The KDA layers keep a **fixed** fp32 state of
   140.8 MiB per sequence (136.0 MiB state matrices + 4.8 MiB conv windows in
   bf16) that does not grow with context. **mHC**: 4 residual streams, one
   projection (`[24, 16384]`) per attention and MLP block. The first 3 layers
   have a dense FFN, the other 42 a MoE (288 routed experts top-8 + 1 shared,
   intermediate 2048). "18B activated" ≈ the weights a decode step reads
   (`active_weight_bytes`: 16.7 B). The official "320B" includes the ≈ 7.43 B MTP
   draft layer, which is not modeled here, nor is the vision tower (≈ 0.56 B); norms,
   conv kernels and the FP8 block scales add 0.007 %. The official FP8 checkpoint
   keeps the KDA projections, `kv_b_proj`, the indexer and `lm_head` in BF16 (a third
   of the weights a decode step reads); this tool applies the selected precision to
   every weight. SGLang keeps this model's KV cache in fp8 on Blackwell and MI355X
   and in bf16 on H100 / H200; this tool uses the selected model precision.
⁷ DeepSeek-V4.1-Flash (`model_type = deepseek_v41`): a **causal encoder–decoder**
   (CED) — layers 0–19 are the encoder and 20–39 the decoder; prefill runs only the
   encoder, and the decoder layers process just the last 128 prompt tokens (SWA
   Bounded Replay; the layer-20 compressor and indexer key projection still see the
   whole prompt — the decoder's global KV is projected from the encoder's last
   hidden state). Every layer is **MLA without `kv_b`** (Q rank 1280, KV rank 512,
   64 heads with 448 + 64 dims; K and V are the same 512-dim latent with RoPE on
   its last 64 dims) with a grouped low-rank output projection (8 groups × rank
   1024). **CSA2**: attention reads a 128-token sliding window plus at most 512
   compressed entries (compress ratio 2 in the encoder, 1 in the decoder; layers
   0–1 have the window only); the compressed KV and the indexer keys are produced
   in only 4 layers (2, 8, 14, 20) and **shared by all 40**; the indexer (32 heads
   × 128) runs on 8 layers (2, 8, 14, 20, then every 4th) and the Reindex layers
   (24, 28, 32, 36) only score a 16,384-entry candidate pool. The KV cache is
   therefore 1600 elements per token and **pinned to the checkpoint's FP4 format**
   (main KV + 1 scale byte per 16 elements, indexer keys MXFP4): 890 B per token,
   the paper's figure, at any selected precision. The routed experts (384, top-6,
   intermediate 2304, + 1 shared) are likewise pinned to **MXFP4** (17/32 B per
   element); every other weight follows the selected precision. "16B activated" ≈
   the weights a decode step reads (`active_weight_bytes`), "8B" the encoder-only
   prefill. **Engram** (layers 1 and 14): a 196.6B-entry FP8 hash table (188.8 GiB
   with its scale bytes) in **host memory**; each token looks up 6144 entries per
   layer and the result goes through a `[25600, 6144]` projection that is
   replicated on every TP rank. mHC: 4 residual streams (`hc_fn [24, 20480]`, F32
   in the checkpoint, counted at the selected precision). The compressor's pooling
   matmul, the top-k sort, norms and the indexer's ReLU / softmax are not counted
   (< 0.001 % of weights); DSpark speculative decoding, DP attention and the vision
   tower are not modeled. The FP4 expert GEMM is native on Blackwell / MI355X;
   Hopper up-converts it to FP8 first (the expert GEMMs on H100 / H200 are really
   ~2× slower than modeled) — this tool counts them at the fp4 peak on every chip.

**17 accelerators**:

| Chip | Peak BF16/FP16 | Memory | HBM BW | Interconnect |
|---|---:|---:|---:|---:|
| **NVIDIA** | | | | |
| A100 40GB | 312 TF | 40 GiB | 1600 GiB/s | 150 GiB/s |
| A100 80GB | 312 TF | 80 GiB | 2039 GiB/s | 150 GiB/s |
| H100 | 989 TF | 80 GiB | 3400 GiB/s | 450 GiB/s |
| GH200 | 1.98 PF | 144 GiB | 4900 GiB/s | 450 GiB/s |
| B100 | 3.5 PF | 192 GiB | 8000 GiB/s | 900 GiB/s³ |
| GB200 | 4.5 PF | 192 GiB | 8000 GiB/s | 900 GiB/s³ |
| **AMD** | | | | |
| MI300X | 1.31 PF | 192 GiB | 5300 GiB/s | 400 GiB/s |
| MI325X | 1.31 PF | 256 GiB | 6000 GiB/s | 400 GiB/s |
| **Google** | | | | |
| TPUv4 | 275 TF | 32 GiB | 1228 GiB/s | 24 GiB/s |
| TPUv5e | 197 TF | 16 GiB | 820 GiB/s | 50 GiB/s |
| TPUv5p | 459 TF | 95 GiB | 2765 GiB/s | 450 GiB/s |
| TPUv6 | 926 TF | 32 GiB | 1640 GiB/s | 100 GiB/s |
| **Intel** | | | | |
| Gaudi 3 | 1.84 PF | 128 GiB | 3675 GiB/s | 300 GiB/s |
| **Huawei** | | | | |
| Ascend 910B | 320 TF | 64 GiB | 600 GiB/s | HCCS 392 GiB/s |
| Ascend 910C | 800 TF | 128 GiB | 3200 GiB/s | HCCS 784 GiB/s |
| Ascend 950PR | 500 TF | 128 GiB · HiBL | 1600 GiB/s | UB 2000 GiB/s |
| Ascend 950DT | 500 TF | 144 GiB · HiZQ | 4000 GiB/s | UB 2000 GiB/s |

Capacity and bandwidth are **binary** units (GiB), because that is what the model
actually uses — GenZ's own bandwidth/capacity prefixes are binary too, while FLOPS
is SI. The numbers are the built-in table's values verbatim.

³ 0.25 µs link latency. Ascend specs are cross-checked public figures (Huawei roadmap,
HC'25 announcements, chip databases); sub-variants differ — use the custom-system
editor for precise sourcing.

## Precision

Seven precisions, all with the exact GenZ multipliers. The compute multiplier scales
the achievable FLOP/s; the memory multiplier scales bytes per element:

| Precision | Compute mult. | Bytes / element | Note |
|---|---:|---:|---|
| `fp32` | 2 | 4 B | |
| `bf16` | 1 | 2 B | default |
| `fp8` | 0.5 | 1 B | |
| `int8` | 0.5 | 1 B | |
| `int4` | 0.25 | 0.5 B | sub-byte — half a byte per element |
| `fp4` | 0.25 | 0.5 B | sub-byte |
| `int2` | 0.125 | 0.25 B | sub-byte — a quarter byte per element |

Sub-byte precisions are the reason the byte accounting uses exact rational arithmetic
(`numerator / denominator`) rather than a float cast — truncating `0.5` to an integer
would silently zero out the whole memory model.

The selected precision applies to every weight and cache — except where a model
**pins** a tensor role to its checkpoint format (quantization-aware-trained): the
routed experts of DeepSeek-V4.1-Flash are MXFP4 (17/32 B per element: 4-bit elements
plus one scale byte per 32) and its KV cache is FP4 with one scale byte per 16
elements (9/16 B per element). Whatever precision you pick, the tool keeps those two
roles in the checkpoint format, applies the selected precision to everything else,
and says so in the summary's format line.

## Presets

Eighteen one-click configurations, each a shape you would actually deploy:

| Preset | Configuration |
|---|---|
| 8B 单卡 | Llama-3.1-8B · 1×H100 · bf16 · 2K context |
| 70B 8卡 | Llama-3.1-70B · 8×H100 (TP 8) · bf16 · 2K context |
| 70B 昇腾 | Llama-3.1-70B · 8×Ascend 910C (TP 8) · bf16 · 2K context |
| Qwen 32B | Qwen2.5-32B · 4×H100 (TP 4) · bf16 · 2K context |
| Qwen3.8 27B | Qwen3.8-27B (hybrid GDN + attention) · 1×H100 · bf16 · 2K context |
| Qwen3.8 32K | Qwen3.8-27B · 1×H100 · bf16 · 32K input + 1K output |
| Qwen4 35B | Qwen4-35B-A3B (MoE 256×8 + 1 shared · sparse attention · GDN) · 1×H100 · bf16 · 2K context |
| Qwen4 35B 32K | Qwen4-35B-A3B · 1×H100 · bf16 · 32K input + 1K output |
| GLM-5.3 8卡 | GLM-5.3 (MLA + DSA sparse attention · MoE 256×8 + 1 shared) · 8×GH200 (TP 8) · **fp8** · 8K input + 1K output |
| GLM-5.3 32K | GLM-5.3 · 8×GH200 (TP 8) · fp8 · 32K input + 1K output |
| GLM-Flash 8卡 | GLM-5.3-Flash (KDA + MLA/DSA hybrid attention · MoE 288×8 + 1 shared) · 8×H100 (TP 8) · **fp8** · 8K input + 1K output |
| GLM-Flash 32K | GLM-5.3-Flash · 8×H100 (TP 8) · fp8 · 32K input + 1K output |
| DS-V4.1 8卡 | DeepSeek-V4.1-Flash (CED encoder–decoder · CSA2 compressed sparse attention + sliding window · Engram · MoE 384×6 + 1 shared) · 8×H100 (TP 8) · **fp8** · 8K input + 1K output |
| DS-V4.1 32K | DeepSeek-V4.1-Flash · 8×H100 (TP 8) · fp8 · 32K input + 1K output (prefill runs the encoder only; KV 890 B per token) |
| 405B 8卡 | Llama-3.1-405B · 8×B100 (TP 8) · bf16 · 2K context |
| int4 量化 | Llama-3.1-8B · 8×H100 · **int4** · 2K context |
| 长上下文 32K | Llama-3.1-8B · 1×H100 · 32K input + 1K output |
| 高并发 b=64 | Llama-3.1-8B · 1×H100 · batch 64 · 2K context |

## Modeling assumptions

Every number this tool produces rests on a small set of assumptions. They are inherited
from GenZ so that the outputs stay comparable, but they are worth stating plainly:

| Assumption | Value | Where it comes from |
|---|---|---|
| On-chip bandwidth | 18000 GiB/s, **same for every chip** | GenZ's `NPU.__init__(onchip_mem_bw=18000)` global default — `get_inference_system` never overrides it per device |
| Compute / memory / comm efficiency | 1.0 (no derating) | GenZ's `system_eff=1`; the custom-system editor lets you lower them |
| Collective | Ring AllReduce / AllGather, 5 µs startup | GenZ `collective_times.py` |
| Weights / KV capacity | **per card, after TP sharding** | Same convention GenZ uses for its own memory check |
| `lm_head` accounting | Rust counts the untied V×D head weights | GenZ's summary table uses tied-embedding accounting and excludes it; the parity test compensates for the difference |
| Decode KV window | `input + output` tokens | Dense attention reads the full context. Sparse attention shares one top-k budget across both segments, apportioned by their candidate counts. CSA2 adds the recent sliding window separately. |
| Hybrid attention | Qwen3.8-27B: KV only for the 16 full-attention layers; GDN state fp32, 146.8 MiB per sequence, constant in context; TP shards it by value heads | Official `config.json` (`layer_types`, `full_attention_interval`, `attn_output_gate`, `mamba_ssm_dtype: float32`) and the safetensors names `in_proj_qkv / in_proj_z / in_proj_a / in_proj_b` |
| GDN prefill chunk | C = 64; the state is read and written once per chunk; intra-chunk matrices stay on-chip (not counted as off-chip traffic) | Common chunk size of the FLA / vLLM kernels |
| GDN compute | decode: `3·Dk + 2·Dv + 3·Dk·Dv` MACs per head per token; prefill: `c·(3·Dk + 2·Dv) + 3·Dk·Dv + c²/6` per token, `c = min(S, C)`; counted at the **model precision's** peak — the kernels do the state math in fp32, so this op's time is a lower bound (≈5 % of prefill) | Chunked gated delta rule (WY representation) matrix count |
| GDN decode state traffic | state read + written from HBM every decode step, i.e. `2 × Hv · Dk · Dv × 4 B` per layer per sequence per step — scales with batch | vLLM `fused_recurrent_gated_delta_rule` kernels |
| MoE routing | all experts are resident; each token goes through top-k of them. A decode step reads the experts hit by **any** of its tokens: `E × (1 − (1 − k/E)^(batch))` under uniform routing (8 of 256 at batch 1, 163 at batch 32, 256 at prefill) — skewed real routing hits fewer, so this is an upper bound. TP shards the expert intermediate dimension; the router, the indexer projection and the PLE projection are **replicated** per card | Qwen4 `experts.gate_up_proj [256, 1024, 2048]` / `down_proj [256, 2048, 512]`, `mlp.gate [256, 2048]`, `shared_expert_gate [1, 2048]`; GLM-5.3 `experts.{gate,up,down}_proj [2048, 6144]` / `[6144, 2048]`, `mlp.gate [256, 6144]` (no shared-expert gate column) |
| Sparse attention (QSA) | each query attends to at most 2048 tokens (512 blocks); the KV cache still holds the whole context, only the reads are capped. The indexer scores every compressed block (4 tokens → 1 key of 128 dims) and its key cache is counted in KV/token | Qwen4 config `indexer_budget 2048`, `indexer_compress_ratio 4`, `indexer_head_dim 128`; `index_qk_proj [640, 2048]` |
| MLA (GLM-5.3) | weight-absorbed form in **both** phases: `QKV down` (Q rank 2048 + KV rank 512 + 64 RoPE, one GEMM from the hidden state), `Q up` (16384 × 2048), `KV up` (28672 × 512 — absorbs q into the latent space and projects the aggregated latent back, so its MACs are exactly m × k per query), `Logit` over 576-dim latents, `Attend` over 512-dim latents **reusing what `Logit` just read** (no second off-chip pass, not counted twice in KV). KV/token = 576 × layers. Under TP only `Q up` / `KV up` / `OutProj` shard by heads; the down-projections, the indexer and the **KV cache are replicated on every rank** | GLM-5.3 `config.json` (`q_lora_rank 2048`, `kv_lora_rank 512`, `qk_nope_head_dim 192`, `qk_rope_head_dim 64`, `v_head_dim 256`), safetensors `q_a_proj [2048, 6144]` / `q_b_proj [16384, 2048]` / `kv_a_proj_with_mqa [576, 6144]` / `kv_b_proj [28672, 512]`; SGLang's DSA kernels (`flashmla_sparse` prefill, `flashmla_kv` decode) work on the compressed KV directly |
| DSA indexer + dense-first MoE (GLM-5.3) | top-k budget 2048 tokens per query; the indexer (32 heads × 128, no compression) runs only on the 21 layers that have their own (`index_topk_freq 4`, `index_skip_topk_offset 3`), the other 57 layers reuse the previous selection; the top-k sort itself is not modeled, and prefill KV reads are counted once per layer as everywhere else. The first 3 layers use a dense FFN (`first_k_dense_replace 3`), the other 75 the MoE block. MTP speculative decoding and DP attention are not modeled | GLM-5.3 `config.json` (`index_topk`, `indexer_types = FFFsssFsss…`, `first_k_dense_replace`, `mlp_layer_types`), transformers `glm_moe_dsa` |
| Gated residual & n-gram table | hyper-connection mixers = two GEMMs each (rank 256 × width 8192), category *Residual*; `block_inject` / norms and the PLE conv are not counted (< 0.02 % of weights). The 20.5B n-gram table is a host-memory lookup: no MACs, no accelerator memory, reported as `host_weight_bytes` | `*_hyper_connection.input_mix_{down,up}`, `ple.key_proj [8192, 2048]`; model card: "35B with 3B activated, plus 20B n-gram embedding" |
| KDA (GLM-5.3-Flash) | the 34 linear-attention layers use the same chunked delta-rule kernel model as GDN (same state size, state traffic and chunk matmuls — the per-channel gate only adds elementwise work): `GDN in` (24,896 × 4096: q, k, v + β + the two rank-128 gate down-projections), `GDN gate` (16,384 × 128: the gate up-projections `f_b` / `g_b`), `GDN core`, `GDN out`. State fp32, 140.8 MiB per sequence, constant in context; conv kernels and norms are not counted. MTP speculative decoding, EP and DP attention are not modeled; the official 1M context is beyond the UI slider (32K) and the analyzer limit (256K) | GLM-5.3-Flash `config.json` (`layer_types = LLLS…`, `linear_attn_config`: 64 heads × 128, `short_conv_kernel_size 4`), safetensors `q/k/v_proj [8192, 4096]`, `f_a_proj` / `g_a_proj [128, 4096]`, `f_b_proj` / `g_b_proj [8192, 128]`, `b_proj [64, 4096]`; transformers `glm5_next` |
| NoPE MLA + key-pool indexer (GLM-5.3-Flash) | the 11 full-attention layers are MLA without a RoPE part: `QKV down` (1536 + 512), `Q up` (16384 × 1536), `KV up` (32768 × 512), `Logit` and `Attend` both over the 512-dim latent (reused on-chip, not counted twice). Each layer has its own indexer (32 heads × 128): every token caches its key and pooling-gate score (256 elements, counted in KV/token), scoring reads all ⌈ctx/4⌉ pools (4 × 256 elements each), MACs are counted on the pooled keys; the pooling matmuls, the top-k sort and the always-selected tail pool are not modeled; prefill indexer reads are counted once per layer over the whole window | GLM-5.3-Flash `config.json` (`q_lora_rank 1536`, `kv_lora_rank 512`, `qk_rope_head_dim 0`, `mla_use_nope`, `index_topk 2048`, `index_kpool 4`), safetensors `kv_a_proj_with_mqa [512, 4096]`, `indexer.wk` / `index_kpool_compress_gate [128, 4096]`; transformers `glm5_next` |
| mHC (GLM-5.3-Flash) | manifold-constrained hyper-connections: 4 residual streams, one GEMM per attention and MLP block (`HC attn` / `HC ffn`, 24 × 16384, category *Residual*, **replicated** on every TP rank); the elementwise stream mixing and the Sinkhorn iterations are not modeled, and the model-level collapse is a plain mean (no weights) | safetensors `hc_{attn,ffn}_fn [24, 16384]`; transformers `DeepseekV4HyperConnection`; `config.json` (`mhc`, `hc_mult 4`, `hc_sinkhorn_iters 20`) |
| CED (DeepSeek-V4.1-Flash) | a causal encoder–decoder: layers 0–19 are the encoder, 20–39 the decoder. Prefill runs only the encoder for the whole prompt; the decoder layers process just the last 128 prompt tokens (SWA Bounded Replay), except the layer-20 compressor and indexer key projection, which run over the whole prompt (the decoder's global KV is projected from the encoder's last hidden state). Decode runs all 40 layers | DeepSeek-V4.1 tech report (CED, Bounded Replay); `config.json` (`compress_ratios`, `kv_source_layer_ids`, `sliding_window 128`); SGLang `--enable-decoder-swa-bounded-replay`, vLLM `decoder_replay` |
| MLA without `kv_b` + grouped output (DeepSeek-V4.1-Flash) | every layer: `QKV down` (Q rank 1280 + KV rank 512, no appended RoPE key — RoPE acts on the last 64 dims of the latent), `Q up` (32,768 × 1280), no `KV up` (K and V are the same 512-dim latent), `Logit` and `Attend` both over the 512-dim latent (reused on-chip), then a grouped low-rank output: `OutProj a` as 8 separate GEMMs (1024 × 4096 each, one per group of 8 heads — the block-diagonal `wo_a [8192, 4096]` counted as one GEMM would overcount MACs 8×) and `OutProj b` (5120 × 8192, row-parallel) | `config.json` (`q_lora_rank 1280`, `kv_lora_rank 512`, `qk_rope_head_dim 64`, `o_lora_rank 1024`, `o_groups 8`); safetensors `wq_a [1280, 5120]`, `wq_b [32768, 1280]`, `wkv [512, 5120]`, `wo_a [8192, 4096]`, `wo_b [5120, 8192]`; there is no `kv_b_proj` |
| CSA2 + hierarchical indexer + sliding window (DeepSeek-V4.1-Flash) | every layer's attention reads a 128-token sliding window (an FP8 ring buffer in the official kernels, modeled as a fixed per-sequence **state** in the KV format) plus at most 512 compressed entries (compress ratio 2 in the encoder, 1 in the decoder; layers 0–1 have the window only). The compressed KV and the indexer keys (32 heads × 128, from the 512-dim latent) are produced in only 4 layers (2, 8, 14, 20) and **shared by all 40**; the indexer runs on 8 layers (2, 8, 14, 20, then every 4th) — Full layers score every compressed position, the Reindex layers (24–36) only a 16,384-entry candidate pool (2048 blocks × 8) picked at layer 20; the other 30 layers (Reuse) read the shared compressed KV with that selection, and layers 0–1 have the window only. The KV cache therefore holds 1600 elements per token. Not modeled: the compressor's gated pooling matmul, the candidate-block selection, the top-k sort, and the halving of prefill indexer work by the causal mask | `config.json` (`compress_ratios = [0, 0, 2 × 18, 1 × 20]`, `kv_source_layer_ids [2, 8, 14, 20]`, `index_source_layer_ids [2, 8, 14, 20, 24, 28, 32, 36]`, `index_topk 512`, `candidate_topk_blocks 2048`, `candidate_block_size 8`, `sliding_window 128`); safetensors compressor `wkv` / `wgate [512, 5120]`, indexer `wk [128, 512]`, `wq_b [4096, 1280]`, `weights_proj [32, 5120]`; SGLang `dsv41_sparse.py` |
| Pinned checkpoint formats (DeepSeek-V4.1-Flash) | the routed experts are MXFP4 (17/32 B per element) and the KV cache FP4 + one scale byte per 16 elements (9/16 B per element; 890 B per token, the paper's figure) **whatever precision is selected**; everything else follows the selected precision. Expert MACs are counted at the fp4 peak (0.25× bf16) — native on Blackwell / MI355X, but Hopper up-converts to FP8 first, so the expert GEMMs on H100 / H200 are really ~2× slower than modeled | `config.json` (`expert_dtype fp4`); safetensors `experts.*.w1` / `w3 [2304, 2560]` (FP4-packed int8) + `scale [2304, 160]` (E8M0), `w2 [5120, 1152]` + `scale [5120, 72]`; the tech report's FP4 KV cache |
| Engram (DeepSeek-V4.1-Flash) | a 196.6B-entry FP8 hash table (188.8 GiB with its scale bytes) in **host memory** — `host_weight_bytes`, no accelerator memory, like the Qwen4 n-gram table; each token looks up 3 n-gram orders × 8 hash heads × 256 = 6144 entries per Engram layer (1 and 14), then a `[25600, 6144]` projection (one key per residual stream + one shared value) that is **replicated** on every TP rank, followed by one AllReduce (6144 elements per token) because the table rows are sharded. The lookup has no MACs; the host ↔ device transfer, the hashing and the gating are not counted | `config.json` (`engram_layer_ids [1, 14]`, 8 hash heads, n-gram orders 2 / 3 / 4); safetensors `engram.embed.weight [384M, 256]` (FP8) + `embed.scale` (E8M0), `wkv [25600, 6144]`; vLLM `cpu_offload` and SGLang host-table recipes; the tech report's RDMA prefetch |

The `onchip_bw = 18000` assumption is the one to be most aware of: it materially affects
decode-phase rooflines (decode puts activations and outputs on-chip), and no public
figure exists for it on most accelerators. The roofline *chart* sidesteps it on the
x-axis — intensity counts off-chip traffic only — but the latency numbers still depend
on it.

## Getting started

```bash
# Fastest check: the modeling core tests (pure Rust, no wasm toolchain needed)
cargo test --workspace

# Run the web UI locally
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
cd crates/web && trunk serve      # → http://localhost:8080

# Release build → crates/web/dist/ (static files, deploy anywhere)
cd crates/web && trunk build --release

# Under a sub-path (e.g. Pages at https://<user>.github.io/Analyzer/) the base URL must match,
# otherwise the page looks for its WASM and scripts at the domain root and stays blank:
cd crates/web && trunk build --release --public-url /Analyzer/
```

`crates/web/Trunk.toml` pins `public_url = "/"` for root deployments; override it on the
command line as above rather than editing the file. The output is plain static files —
any static host works, and the WASM must be served with `Content-Type: application/wasm`
(most hosts and `trunk serve` already do; otherwise the browser falls back to a slower
`instantiate` path).

`Trunk.toml` builds with the `web-release` Cargo profile (`opt-level = "z"` + LTO, no
overflow checks) defined in the root `Cargo.toml`; the plain `release` profile belongs to
the `genz` CLI. A release build is **≈500 KB** of WASM plus ~35 KB of JS; the whole `dist/` (fonts and
the vendored ECharts included) is about 1.5 MB. A debug build is roughly 25× larger —
always pass `--release` when you deploy.

CI runs `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test`, a WASM build
and a release Trunk build on every push to `main` and every pull request — plus a
bundle-size gate that fails if the release WASM exceeds 1 MB.

## Honest limitations

This is an **analytical approximation**, not a simulator: no scheduler, no kernel
fusion, no CUDA-graph effects, no non-linear attention kernels. Target error is
±5–10% versus real serving — right for architecture exploration and order-of-magnitude
decisions, not for performance contracts.

Concretely, the web app does not model: expert / pipeline parallelism, DP attention,
chunked prefill, speculative decoding (including MTP), continuous batching, or the
KV-cache offload hierarchy — the `genz` CLI in this repository covers the first five
(see [Two analyzers](#two-analyzers-in-one-repository)).

## FAQ

**Is my data sent anywhere?** No. The entire model runs in your browser as WASM; there
is no server, no telemetry, and no network request after the page loads.

**Why does int4 use a quarter of the memory of bf16?** Because the per-element byte
count is 0.5 instead of 2 — a factor of four. Quantization does not change the number
of parameters, only how many bytes each one occupies.

**What is TP and how do I pick it?** Tensor parallelism splits each matrix across
cards. Pick the largest TP that keeps the model resident: TP 8 on H100 turns a 70B
model from ~141 GB of weights (~131 GiB) into ~16 GiB per card.

**Why are the numbers lower than what I measure?** This model has no scheduler, no
kernel-level fusion and no queueing delay. It is a roofline: an optimistic bound with
the efficiency factors turned down.

**Can I use a model or chip that isn't in the tables?** Yes — the editors in the left
sidebar accept any architecture and any hardware spec, including custom `on-chip`
bandwidth and efficiency factors.

**Why Rust and not Python?** The modeling core is a pure function with no dependencies,
which makes it testable on the host, portable to WASM, and fast enough to recompute the
whole model on every change.

## Roadmap

- [x] MoE operators (tensor-parallel only)
- [ ] Expert parallelism
- [ ] Pipeline parallelism & automatic strategy search
- [ ] Chunked prefill & speculative decoding
- [ ] Pareto frontier (latency vs. throughput over batch/TP)

## Contributing

Issues and pull requests are welcome. The modeling core is the part that matters: if
you change a formula, keep the GenZ parity fixtures green and add a case that covers
the change — that suite is the only thing standing between a plausible-looking number
and a correct one.

```bash
cargo test --workspace                  # GenZ parity + analyzer unit tests + web option/format tests
cargo clippy --workspace --all-targets -- -D warnings
```

## License & acknowledgements

[MIT](LICENSE). The modeling formulas, efficiency factors and precision-multiplier
tables are ported from [GenZ-LLM-Analyzer](https://github.com/astra-sim/GenZ-LLM-Analyzer)
(MIT, ICCAD'26, now named ECHELON). `crates/analyzer` is a derivative work, so the
upstream copyright notice and MIT text are kept verbatim in [`LICENSE-GenZ`](LICENSE-GenZ);
`index.html` copies it into every build, and a test fails if it goes missing.
`crates/web/assets/js/echarts.min.js` is a vendored,
byte-identical copy of `dist/echarts.min.js` from the npm package
[ECharts 5.6.0](https://echarts.apache.org/) (Apache-2.0, © The Apache Software Foundation).
Its license texts are mirrored from the same package — with the package's layout intact —
into `crates/web/assets/js/echarts-license/` (`LICENSE`, `NOTICE`, and the BSD-3 text for
the embedded d3 code in `licenses/LICENSE-d3`); `index.html` copies the whole `assets/js`
directory, so they ship with every build. A test fails if the bundle's version string and
this section ever disagree.

The bundled webfonts — [IBM Plex Sans](https://github.com/IBM/plex) and
[IBM Plex Mono](https://github.com/IBM/plex) (Copyright © 2017 IBM Corp., Reserved Font
Name "Plex") and [Chakra Petch](https://github.com/m4rc1e/Chakra-Petch) (Copyright 2018
The Chakra Petch Project Authors) — are unmodified copies of the latin subsets published
by [Fontsource](https://fontsource.org/), distributed under the SIL Open Font License
1.1. The license texts sit next to the font files in `crates/web/assets/fonts/`
(`OFL-IBM-Plex.txt`, `OFL-Chakra-Petch.txt`), and a test fails if a font family is ever
added without its license.
