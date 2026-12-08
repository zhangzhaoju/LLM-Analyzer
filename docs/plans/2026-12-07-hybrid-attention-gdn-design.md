# 混合注意力建模(Gated DeltaNet + 全注意力)与 Qwen3.8-27B — 设计文档

日期:2026-12-07
状态:已与用户确认(建模方式 → 公式与预设),已实施
范围:`analyzer`(`model.rs` / `ops.rs` / `roofline.rs` / `analyze.rs` / `lib.rs`)、
`web`(`app.rs` 显存格、`panels.rs` 模型概要、`charts/kv_growth.rs`、`summary.rs`、`presets.rs`、`style.css`)、两份 README

## 1. 背景

用户要求「分析 Qwen3.8 27B 模型,增加该模型」。官方 `config.json`(`model_type = qwen3_5`)表明它**不是**普通的 GQA 稠密模型,
而是混合注意力:64 层里 48 层是 Gated DeltaNet(线性注意力,`layer_types` 以 4 层为周期,前 3 层线性、第 4 层全注意力),
16 层是带输出门的全注意力。

若按普通 GQA 建模(把 64 层全算成 KV 层),误差是:

| 口径 | 近似(GQA) | 真实(混合) | 偏差 |
|---|---|---|---|
| KV / token(bf16) | 256 KiB | 64 KiB | **4×** |
| 每序列固定状态 | 0 | 146.8 MiB(不随上下文增长) | 漏项 |
| 256K 上下文单卡显存 | 权重 + 64 GiB → 误报 OOM | 权重 + 16 GiB | **结论相反** |
| TPOT 随上下文 | 64 层都在涨 | 只有 16 层涨 | 斜率 4× |

用户选择按混合注意力真实建模。上游 GenZ 没有 GDN 算子,**这个模型没有 parity**;公式自定、单测钉住、用公开实测做 sanity check(§7)。

## 2. 模型数据

`ModelConfig` 新增 `hybrid: Option<HybridAttn>`;现有 10 个模型与自定义编辑器全是 `None`,GenZ parity 路径不变。

```
HybridAttn   { full_attention_interval: u64, attn_output_gate: bool, linear: LinearAttn }
LinearAttn   { key_heads: Hk, key_dim: Dk, value_heads: Hv, value_dim: Dv, conv_kernel, state_elem_bytes }
```

层 `i`(从 0 起)是全注意力 ⇔ `(i + 1) % interval == 0`(与官方 `layer_types` 一致:第 3、7、…、63 层)。

Qwen/Qwen3.8-27B:`(V, D, Df, fi, L, H, Hkv, Dq) = (248320, 5120, 17408, 2, 64, 24, 4, 256)`,
`hybrid = { interval 4, gate true, linear { Hk 16, Dk 128, Hv 48, Dv 128, kernel 4, state fp32 } }`。
依据:`config.json`(hidden 5120、64 层、H 24 / Hkv 4 / Dq 256、`attn_output_gate: true`、
`linear_num_{key,value}_heads` 16 / 48、`linear_{key,value}_head_dim` 128、`linear_conv_kernel_dim` 4、
`mamba_ssm_dtype: float32`)与 `model.safetensors.index.json`(`linear_attn.in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / conv1d / out_proj`)。

忽略:视觉塔(约 0.6 B,只在图文输入时运行)与 MTP 草稿头(投机解码用)。

## 3. 算子序列

每层的 FFN、AR、Embedding / Head 不变。注意力部分按层型替换:

| 层型 | 算子 | 形状 / 口径 |
|---|---|---|
| 全注意力 + 输出门 | `QKV+gate` → Logit → Attend → `OutProj` | QKV 的 m = 2·H·Dq(q 与门各一份)+ 2·Hkv·Dq;其余与现在完全相同 |
| GDN | `GDN in` → `GDN core` → `GDN out` | 见下 |

- `GDN in`(Gemm,类别 QKVO):m = 2·Hk·Dk + 2·Hv·Dv + 2·Hv(q、k、v、输出门 z、每头标量 a 与 b),k = D。TP:头数按 `⌈/tp⌉` 分片。
- `GDN out`(Gemm,类别 QKVO):m = D,k = Hv·Dv。
- `GDN core`(新变体 `Op::Gdn`,类别 Attention):
  - **decode**(每步 1 token):每头 MACs = 3·Dk + 2·Dv + 3·Dk·Dv(读状态 kᵀS、写状态、出参 q·S);
    片外流量 = 状态读 + 写 = 2·Hv·Dk·Dv·4 B(+ 卷积窗口与激活)。
  - **prefill**(分块,C = 64):每 token 每头 MACs = c·(3·Dk + 2·Dv) + 3·Dk·Dv + c²/6,c = min(S, C)
    (块内 K·Kᵀ / 三角求逆 / T·Kβ / T·U / Q·Kᵀ·U 五类矩阵乘 + 块间状态读写);片外流量 = 每块一次状态读 + 写。
  - 卷积:每 token `conv_channels × kernel` MACs(与 GDN 核心合并计入),卷积窗口 `(kernel − 1) × conv_channels` 计入输入流量。
  - `conv_channels = 2·Hk·Dk + Hv·Dv`(q、k、v 三路共享一个卷积)。
- 类别映射:`GDN in/out` → QKVO,`GDN core` → Attention。分解图的五类图例不变。

`Tensors` 新增 `s`(状态字节,**恒在片外**,不随模型精度缩放),计入 `total_bytes` / `offchip_bytes` / `roofline::tensor_time`。

## 4. 口径变化

- `kv_elems_per_token = 2 × 全注意力层数 × Hkv × Dq`(Qwen3.8:16 层 → 64 KiB/token,bf16)。
- 新增 `Report.state_bytes`(**每卡**,含 batch,TP 按 value 头分片)与 `state_bytes_per_seq`(整机口径):
  `Σ_线性层 Hv·Dk·Dv × 4 B + 卷积状态`,Qwen3.8 为 144 MiB + 2.8 MiB = **146.8 MiB / 序列**,不随上下文增长。
- `total_bytes = weight + state + kv`,`fits_in_memory` 据此判断。
- `total_params` 按层型分别累加:26,893,352,960(≈ 26.9 B,与「27B」相符)。
- `validate` 增加 interval / Hk / Dk / Hv / Dv / kernel ≥ 1 的检查。

## 5. 假设与边界(写进 README)

1. GDN 核心的 MACs 按模型精度的峰值算力计。实际内核的状态运算是 fp32(配置 `mamba_ssm_dtype = float32`),
   累加与矩阵乘的输入精度因实现而异 —— 这一项在 prefill 里约占 5%(FFN 的 1/10),是 TTFT 的下界偏差来源之一。
2. 分块大小 64(FLA / vLLM 常用);块内中间矩阵视为片上,不计片外流量。
3. 解码每步状态从 HBM 读一遍、写一遍(vLLM `fused_recurrent` 内核的口径);按 batch 线性增长。
4. 忽略视觉塔、MTP 草稿头、RoPE / 归一化 / 门控逐元素运算。
5. 无 GenZ parity(上游没有 GDN)。

## 6. UI

- 显存格:容量条变三段「权重 | 状态 | KV」,图例加「状态」,说明行加「状态 / 序列」;非混合模型不显示状态段(布局不变)。
- KV 增长图:基线 = 权重 + 状态,图例「权重+状态」(非混合模型仍叫「权重」);交点 / 状态文案同步。
- 模型概要:混合模型多两行「层排布」「状态 / 序列」。
- 摘要文本:显存行加「状态」。
- 预设加两个(保持 2×5 网格):「Qwen3.8 27B」(单卡 H100 · bf16 · 2K)、「Qwen3.8 32K」(32K 输入 + 1K 输出)。

## 7. 验证

- 单测:参数量精确值、KV/token、状态/序列、算子序列(16 个 `QKV+gate` + 48 组 `GDN in/core/out`)、
  闭式值 = 逐算子求和、TP 分片、`validate` 拒绝路径、现有 28 组 parity 不动、README 目录行。
- `cargo fmt --check`、clippy(host + wasm32)零警告;Playwright 验收:新模型的显存格三段、KV 图图例、概要行、打印。
- Sanity check:单卡 H100 bf16 的 TPOT 上界 vs 公开实测(prefillsystems.com:4 卡 NVFP4 单流 64 tok/s 无投机解码;
  hybrid-llm-serving:单卡 H100 的 CUDA graph 限制说明小算子发射开销显著)。roofline 给的是上界,实测慢于它是预期的。

## 8. 实施中与设计不同的地方

- **参数量修正**:设计稿手算的 26,901,217,280 是笔误(16,480 × 5120 算错),
  按 config 精确求值是 26,893,352,960;单测钉的是后者。
- **GDN 核心的 MACs 计入卷积**:`m × conv_channels × kernel` 与 delta 规则合并成一个算子,
  不再单列卷积算子(它的 MACs 只有 FFN 的 1/2000,单列没有信息量)。
- **`Tensors.s` 是字节数**(不是元素数):状态元素字节数独立于模型精度(fp32),
  塞进 `mem_bytes(elems, bits)` 的换算路径反而要特判。
- **常驻状态从算子图聚合**:`Op::state_bytes(batch, bits)` 新方法(decode 的每个 GDN core 带一层),
  `Report.state_bytes` 由它求和得到(每卡、含 batch),与闭式 `ModelConfig::state_bytes_per_seq`
  在 tp=1、batch=1 时相等 —— 和 KV 的「闭式 = 逐算子求和」是同一套约束。
- **KV 增长图的图例**:混合模型的增长线叫「总需求」而不是「权重+状态+KV」——
  后者在 ~300px 宽的面板里折成两行、压住图区(实测)。
- **显存格的状态说明另起一行**:接在「每序列 KV」后面会把「状态」两个字从中间折断(实测)。
- **自定义模型编辑器加了一行提示**:混合参数没有表单字段,从 Qwen3.8 进入自定义时
  写明「沿用起点模型,不可编辑」,免得用户改了层数以后以为 KV 该按全部层算。
- **算子生成重构成共享前导**:`Shards` 把两个相位重复的分片代码收成一处(顺带消掉了
  第三轮审查提到的「两段分片前导重复」)。
