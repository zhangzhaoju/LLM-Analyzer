# Qwen4-35B-A3B:MoE + 稀疏注意力 + 门控残差 + n-gram 表 — 设计文档

日期:2026-12-07
状态:已与用户确认(完整建模;两个 bf16 单卡预设),已实施
范围:`analyzer`(`model.rs` / `ops.rs` / `analyze.rs` / `lib.rs`)、`web`(`panels.rs` 概要、`charts/breakdown.rs` 类别、`presets.rs`、`app.rs` 显存说明)、两份 README
分支:`feat/qwen4-moe`(基于 `feat/hybrid-attention`,复用混合注意力 / GDN 的全部机制)

## 1. 事实(三方核对)

`Qwen/Qwen4-35B-A3B`(2026-12-03 发布,`model_type = qwen4_moe`):

| 来源 | 内容 |
|---|---|
| `config.json` | 隐维 2048、40 层(`layer_types` 30 线性 + 10 全注意力,`full_attention_interval 4`)、H 16 / Hkv 2 / Dq 256、V 248320;`num_experts 256`、`num_experts_per_tok 8`、`moe_intermediate_size 512`、`shared_expert_intermediate_size 512`;`indexer_budget 2048`、`indexer_compress_ratio 4`、`indexer_n_heads 4`、`indexer_kv_heads 1`、`indexer_head_dim 128`;`hc_count 4`、`hc_lowrank 256`;`ple_layer_ids [1]`;`output_gate_type sigmoid`;线性注意力 16 键头 / 32 值头 × 128、卷积核 4、状态 fp32 |
| safetensors 形状 | `experts.gate_up_proj [256,1024,2048]`、`experts.down_proj [256,2048,512]`、`mlp.gate [256,2048]`、`shared_expert_gate [1,2048]`、`shared_expert.{gate,up}_proj [512,2048]` / `down_proj [2048,512]`;`q_proj [8192,2048]`(2·H·Dq,带输出门)、`k/v_proj [512,2048]`、`o_proj [2048,4096]`、`indexer.index_qk_proj [640,2048]`;`*_hyper_connection.input_mix_{down [256,8192],up [8192,256]}`、`block_inject [4,8192]`;`ple.key_proj [8192,2048]`、`ple.value_proj [2048,2048]`;n-gram 嵌入表 128 片 × `[1250028,128]` |
| 模型卡 | 35B 总 / 3B 激活,**另加 20B n-gram 嵌入与 2B MTP**;「n-gram 嵌入不增加算力与加速器显存开销」;QSA 预算 512 块或 2048 token;1M 上下文 |

按形状求和:专家 32.21B + 词嵌入/头 1.02B + GDN 1.01B + 注意力(含 indexer 投影)0.29B + 门控残差 0.34B + 共享专家 0.13B + 路由 0.02B + PLE 投影 0.02B = **35,038,710,016**(=「35B」)。
n-gram 表 20,480,458,752 单列为主机内存;MTP 不计;视觉塔不计。

## 2. 数据模型

```
ModelConfig {
  …, hybrid: Option<HybridAttn>,
  moe:        Option<MoeConfig { experts, top_k, expert_dim, shared_expert_dim }>,
  sparse_attn: Option<SparseAttn { budget_tokens, indexer: Option<Indexer { heads, key_heads, dim, compress }> }>,
  residual:   Option<GatedResidual { branches, rank }>,     // 门控残差(hyper-connections)
  ple:        Option<PleConfig { layer, key_cols, value_cols }>,
  host_weight_elems: u64,                                   // 主机侧常驻权重(n-gram 表)
}
```
现有 11 个模型全是 `None` / 0,GenZ parity 路径不变。MoE 模型里 `intermediate_size` 不再参与计算(共享专家用 `shared_expert_dim`)。

## 3. 算子(每层)

| 块 | 算子 | 口径 |
|---|---|---|
| 注意力 | 同混合注意力:`QKV+gate`(m 加上 indexer 投影列 `(heads + key_heads)·dim`)→ `Indexer` → `Logit` / `Attend` → `OutProj` | **稀疏注意力**:`Logit` / `Attend` 的 n = min(窗口, budget_tokens);`Indexer` 是 `Op::Attn{Logit, h = 4, d = 128, hkv = 1}`,n = ⌈窗口 / compress⌉(对全部块打分,不受预算限制),其 w 张量 = 压缩键缓存 |
| GDN | 同混合注意力 | — |
| 残差 | `HC attn mix` ×2、`HC mlp mix` ×2、`HC top mix` ×2(新类别 **Residual**) | down:Gemm{m = rank, k = branches·D};up:Gemm{m = branches·D, k = rank};TP 沿 D 分片 |
| FFN | `router`(Gemm m = E + 1,含 `shared_expert_gate`)→ **`Op::Experts`** → `up+gate` / `down`(共享专家,稠密 FFN) | 见下 |
| PLE | 第 `ple.layer` 层多一个 `PLE proj`(Gemm m = key_cols + value_cols) | n-gram 表本身只查表,不算 |

`Op::Experts { experts: E, top_k: k, dim: Dm′, d: D, n: 每序列 token 数 }`:
- 常驻权重:`E × 3 × Dm′ × D`(TP 分片中间维 Dm′ = ⌈Dm/tp⌉);
- MACs:`batch × n × k × 3 × Dm′ × D`(每 token 只过 k 个专家);
- **流量**:一步之内被至少一个 token 命中的专家数 `E_eff = E × (1 − (1 − k/E)^(batch·n))`(均匀路由假设,是流量的上界),
  `w = E_eff × 3 × Dm′ × D`;batch·n = 1 时恰为 k,prefill 时 ≈ E(全部专家各读一遍)。
- `a` / `o` = `batch × n × k × D`(专家读入 / 写出)。

## 4. 口径变化

- `kv_elems_per_token`(展示)= 全注意力层数 × (2·Hkv·Dq + indexer dim ÷ compress):Qwen4 为 10 × (1024 + 32) = 10,560 元素 = **20.6 KiB/token**(bf16)。
- **KV cache 改为闭式计算**(之前是 decode Attn 算子的 `w` 张量求和):稀疏注意力下算子只读预算内的 token,但缓存仍存全上下文。
  `kv_bytes = batch × Σ_全注意力层 [2·⌈Hkv/tp⌉·Dq·(in + out) + idx_dim·(⌈in/c⌉ + ⌈out/c⌉)] × 字节`;
  纯 GQA / 混合模型下与逐算子求和逐位相等(单测继续交叉验证,GenZ parity 不变)。
- 新增 `Report.active_weight_bytes`(每卡,**batch 1 时每 token 读的权重**:decode 算子 `w` 张量之和)与 `Report.host_weight_bytes`(主机内存)。
- `total_params` 加上专家 / 路由 / 共享专家 / 门控残差 / indexer 投影 / PLE 投影;`host_weight_elems` 不计入参数量。
- `validate`:experts / top_k(≤ experts)/ expert_dim / budget / indexer 各维 / branches / rank / ple 列数 ≥ 1,`ple.layer < 层数`。

## 5. 假设与边界(写进 README)

1. 路由均匀且独立:`E_eff` 公式是期望值;真实路由更倾斜 → 命中专家更少 → 我们的 decode 流量是上界。
2. 只建模 TP(专家中间维分片),不建模 EP(roadmap)。
3. 稀疏注意力:每个查询恰好读预算内的 token(2048);indexer 对全部压缩块打分。
4. n-gram 表在主机内存(模型卡口径):不计显存、不计算力;每个 token 只查一行。
5. 门控残差的 `block_inject` / 归一化、PLE 的卷积与归一化、RoPE 等逐元素运算不计(参数占比 < 0.02%)。
6. MTP(2B)与视觉塔不计;无 GenZ parity。

## 6. UI

- 模型概要:MoE 行「专家 256 × top-8 + 1 共享」与「激活权重 / token」;稀疏注意力行「稀疏注意力预算 2048 token」;主机内存行(仅 n-gram 表 > 0)。
- 分解图 / 明细表:新类别「Residual」(图例只在出现该类别时列出)。
- 预设加两个(共 12,2×6):「Qwen4 35B」(1×H100 · bf16 · 2K,权重 65.3 GiB)、「Qwen4 35B 32K」。
- README:目录表 12 行、预设 12 个、建模假设加 MoE / 稀疏注意力 / 门控残差 / n-gram 四行。

## 7. 验证

- 单测:参数量 35,038,710,016(+ 主机 20,480,458,752)、KV/token 20.6 KiB、KV 闭式 = 逐算子求和(tp=1)、
  `E_eff` 在 batch·n = 1 时 = k、随 batch 单调趋近 E、算子序列计数、稀疏预算封顶、validate 拒绝路径、现有 parity 不动。
- fmt / clippy(host + wasm32)零警告;Playwright:Qwen4 预设的概要行、图例 6 类、显存、32K 预设;原有验收不回归。

## 7.1 公开实测锚点(SGLang cookbook,2026-12-07)

SGLang 的 Qwen4-35B-A3B cookbook 给了唯一的公开数字(RTX PRO 6000 96 GB,Blackwell,NVFP4 权重,
8K 输入 + 1K 输出,c = 1,带 MTP 投机解码,每步接受 3.49 个 token):中位 decode 401 tok/s、TTFT 2.1 s、
峰值显存 46.9 GiB(表在 GPU)/ 27.9 GiB(表在主机);RTX 5090 每输出 token 2.25 ms。
checkpoint 体积 BF16 106 GiB(含 PLE 表 ~38 GiB)、FP8 56 GiB、NVFP4 44 GiB —— 我们的 n-gram 表 38.15 GiB(bf16)与之吻合。

对照我们的 roofline(H100 bf16 TP1,batch 1,无投机):每步 1.87 ms = 536 tok/s。实测每步 ≈ 8.7 ms
(3.49 token / 401 tok/s),慢 4–5×:40 层混合结构每步几百个小 kernel 的发射开销、投机解码的额外验证流量,
都是 roofline 不建模的 —— 与 Qwen3.8 的结论一致,roofline 是上界。SGLang 默认 `--mamba-ssm-dtype bfloat16`
(状态减半)、可选把 n-gram 表留在 GPU(`--no-ple-offload-embedding`),README 脚注已注明。

## 8. 实施中与设计不同的地方

- **KV cache 改为闭式计算**:设计稿只写了「稀疏注意力下窗口封顶」,实施时发现封顶后 decode 算子的
  `w` 求和不再等于缓存大小,于是把 `kv_bytes` 的来源从「逐算子求和」换成
  `ModelConfig::kv_elems_per_card(in, out, tp)`(每卡 ⌈Hkv/tp⌉ 个头 + 复制的 indexer 键)。
  纯 GQA / 混合模型下两者逐位相等,28 组 GenZ parity 不动。
- **参数量**:按张量形状逐项求和是 35,033,268,224(比全部张量之和少 0.016%:门控残差的
  `block_inject` / 归一化、PLE 的卷积与归一化不计);设计稿 §1 的 35,038,710,016 是全部张量的和。
- **TP 下的复制件**:路由(E + 1 列)、indexer 投影(640 列)、PLE 投影与门控残差的秩按**每卡复制**计
  (宽度按 D 分片),所以 Qwen4 的「每卡权重 × tp」略高于总量(TP 8:4,435,263,488 × 8 B)——
  与稠密模型「整除时恰好相等」不同,单测把这个差别钉住了。
- **小投影折叠**:`shared_expert_gate [1, D]` 并进 router(m = E + 1),`index_qk_proj` 并进 `QKV+gate`
  (算子名不变);PLE 的 key / value 投影合成一个 `PLE proj`。
- **门控残差**:每个混合器是两个 GEMM(down / up,同名聚合),新类别 `OpCategory::Residual`;
  分解图的图例改为「只列这份报告里出现的类别」—— 否则稠密模型的图例会多一个点不动的 Residual。
  副作用:TP 1 的稠密模型图例从 5 项变 4 项(没有通信算子就不列「通信」)。
- **新增 `Report.active_weight_bytes`**(batch 1 每个解码步读到的权重,Qwen4 为 6.18 GiB ≈ 官方「3B 激活」)
  与 `Report.host_weight_bytes`;UI 的模型概要多「专家」「激活权重 / token」「稀疏注意力」「主机内存」四行,
  摘要文本多「激活」「主机」两行。概要里的长值曾折行(「256 × top-8 + 1 共享」),改短并把说明放进 title。
- **自定义编辑器提示**泛化为 `inherited_features`:列出混合注意力 / MoE / 稀疏注意力 / 门控残差 / PLE / n-gram 表
  全部继承项(之前只写混合注意力)。
- **验证数字**:workspace 测试 171 项(analyzer 95 + parity 1 + 目录 4 + web 71);浏览器验收新增
  `/tmp/roofline_ui/check_qwen4.cjs` 24 项,混合 32 项、原有 37 + 18 项不回归(根路径与 `/Analyzer/` 的 release 构建各一遍);
  release wasm 495 KB(README 改为「≈500 KB」)。
