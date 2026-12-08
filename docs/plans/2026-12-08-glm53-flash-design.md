# GLM-5.3-Flash:KDA + NoPE-MLA/DSA 混合排布 + 键池 indexer + mHC 残差 — 设计文档

日期:2026-12-08
状态:已与用户确认(完整建模;H100 8 卡一对预设),已实施并验证 —— 结论见 §7.2,与设计的出入见 §8
范围:`analyzer`(`model.rs` / `analyze.rs`;`ops.rs` 只给 `Op::Attn` 加一个 `kv_dim` 字段,见 §8)、`web`(`panels.rs` 概要、`presets.rs`、`editors.rs`)、两份 README
分支:`feat/glm53-flash`(叠在 `feat/glm53-mla-dsa` 上 —— MLA / indexer 的实现都在那条分支,尚未合并)

## 1. 事实(三方核对)

`zai-org/GLM-5.3-Flash`(`model_type = glm5_next`,`Glm5NextForConditionalGeneration`;FP8 块量化 [128, 128] 的 checkpoint,
62 个 safetensors 分片;另有 `zai-org/GLM-5.3-Flash-BF16`;MIT 许可):

| 来源 | 内容 |
|---|---|
| `config.json`(text_config) | 隐维 4096、45 层:`layer_types` = `LLLS` 重复 —— 34 层 `linear_attention`(KDA)+ 11 层 `deepseek_sparse_attention`(第 3、7、…、43 层);`linear_attn_config`:64 头 × 128、`short_conv_kernel_size 4`、`gate_lower_bound −5.0`;MLA:`q_lora_rank 1536`、`kv_lora_rank 512`、`qk_nope_head_dim 256`、**`qk_rope_head_dim 0`**(`mla_use_nope true`)、`v_head_dim 256`、H = Hkv = 64;DSA:`index_n_heads 32`、`index_head_dim 128`、`index_topk 2048`、**`index_kpool 4`**(`index_kpool_compress`、`index_kpool_always_select_tail`)、`indexer_types` 全是 `full`(每个稀疏层自带);MoE:`n_routed_experts 288`、`num_experts_per_tok 8`、`n_shared_experts 1`、`moe_intermediate_size 2048`、`first_k_dense_replace 3`、稠密 FFN 12288;**mHC**:`mhc true`、`hc_mult 4`、`hc_sinkhorn_iters 20`、`hc_eps 1e-6`;V 154880、`tie_word_embeddings false`;上下文 1,048,576;`num_nextn_predict_layers 1`(MTP,不计);视觉塔 24 块 / 隐维 1024 / patch 14(不计) |
| safetensors 形状 | KDA 层:`q/k/v_proj [8192,4096]`、`{q,k,v}_conv1d [8192,1,4]`、`f_a_proj` / `g_a_proj [128,4096]`、`f_b_proj` / `g_b_proj [8192,128]`、`b_proj [64,4096]`、`o_proj [4096,8192]`(全部 BF16);MLA 层:`q_a_proj [1536,4096]`、`q_b_proj [16384,1536]`、`kv_a_proj_with_mqa [512,4096]`、`kv_b_proj [32768,512]`(BF16)、`o_proj [4096,16384]`(FP8);indexer:`wq_b [4096,1536]`、`wk [128,4096]`、`index_kpool_compress_gate [128,4096]`、`weights_proj [32,4096]`(BF16)、`k_norm {weight,bias} [128]`、`index_kpool_compress_ape [4,128]`;每层 `hc_{attn,ffn}_fn [24,16384]`(BF16)+ `_base [24]` + `_scale [3]`(F32);MoE:`experts.N.{gate,up}_proj [2048,4096]` / `down_proj [4096,2048]`(FP8)、`mlp.gate [288,4096]`、`e_score_correction_bias [288]`;`embed_tokens` / `lm_head [154880,4096]` |
| 参考实现 | transformers `glm5_next`(modular)与 `deepseek_v4` 的 `DeepseekV4HyperConnection`:① **KDA** = 逐通道门控的 delta 规则:q/k/v 过深度因果卷积(核 4)并 l2 归一,每 token `S ← S·exp(g)`(g 逐通道 = −5·sigmoid(exp(A_log)·(f_b(f_a(x)) + dt_bias)))、`S ← S + k ⊗ ((v − Sᵀk)·β)`(`β = sigmoid(b_proj(x))`)、`o = Sᵀq`;prefill 按 64 分块,decode 逐步递推;状态 fp32 `[64,128,128]` / 层 / 序列;输出过带门 RMSNorm(门 = `g_b(g_a(x))`)再 `o_proj`。② **indexer 键池**:每 token 缓存 `k`(128)+ 池化门分数(128)+ 有效位(1),打分时每 4 个 token 一池做 softmax 加权平均,`select_k = 2048 ÷ 4 = 512` 池 → 2048 token,不完整的尾池总是入选;③ **NoPE MLA**:latent 512 维直接缓存(没有 RoPE 键),`kv_b` 展开成 K 64×256 / V 64×256;④ **mHC**:每 token 4 条残差流,块前把拼接后的流(16384)过无权 RMSNorm 与 `fn [24,16384]`,拆成 pre(4)/ post(4)/ comb(16),comb 经 Sinkhorn(20 次)投影成双随机矩阵;`h ← post_i·out_i + combᵀ·residual`;模型级没有可学习的汇合头(4 条流取平均) |
| 模型卡 / cookbook / 博客 | 「320B total parameters and just 18B active parameters」;「首个原生多模态 GLM-5」;「hybrid architecture combining sparse and linear attention」;mHC(Manifold-Constrained Hyper-Connections);1M 上下文 |

按形状逐项求和(**只算矩阵**,文本模型 45 层):KDA 137,625,600/层 × 34 = 4.68B、MLA 117,440,512 × 11 = 1.29B、
indexer 7,471,104 × 11 = 0.08B、稠密 FFN 150,994,944 × 3 = 0.45B、MoE 7,274,102,784 × 42 = 305.51B、
mHC 786,432 × 45 = 0.035B、词嵌入 + lm_head 1.27B = **313,322,766,336**。
再加 FP8 块_scale 18,739,200、卷积核 3,342,336、归一化 / 小向量 / 路由偏置 703,294,恰好等于 checkpoint 文本模型
313,345,551,166;加 MTP 草稿层 7,433,042,464(本身是一个 DSA + MoE 层 + `eh_proj [4096,8192]`)= 320,778,593,630
(= 官方「320B」);加视觉塔 563,627,008 = 全部张量 321,342,220,638。
每个解码步读到的权重 = **16,738,287,616**(含 lm_head、不含词嵌入查表;官方口径「18B 激活」)。

混合精度:官方 FP8 checkpoint 只量化 MoE / 稠密 FFN 与 MLA 的 `q_a` / `q_b` / `kv_a` / `o_proj`;
KDA 全部投影、`kv_b_proj`、indexer 与 lm_head 仍是 BF16 —— 占每 token 激活权重的 **33%**。
本工具沿用「全部权重按所选精度」的口径(与 GLM-5.3 一致):TP 8 下每卡少算约 0.6 GB,H100 上折合每步约 0.18 ms。

KV / 状态(闭式,整机口径):KV = 11 × (512 + 2×128 + 1) = **8,459 元素/token**(bf16 16.5 KiB;GLM-5.3 是 93 KiB;
实施时去掉了那 1 个有效位 → 8,448 元素/token,见 §8);
KDA 状态 = 34 × (64 × 128 × 128 × 4 B + 卷积窗口 3 × 24,576 × 2 B) = **140.8 MiB / 序列**(bf16;卷积窗口跟随所选精度,
fp8 下 138.4 MiB),不随上下文增长。

## 2. 数据模型

```
ModelConfig {
  …, mla: Option<MlaAttn>, hybrid: Option<HybridAttn>, moe: Option<MoeConfig>,
  sparse_attn: Option<SparseAttn>, residual: Option<GatedResidual>,
  mhc: Option<ManifoldHyperConnections { streams }>,   // 新:流形约束超连接(GLM-5.3-Flash;与 residual 互斥)
}
HybridAttn { full_attention_interval, attn_output_gate, linear: LinearAttn }
LinearAttn  { key_heads, key_dim, value_heads, value_dim, conv_kernel, state_elem_bytes,
              gate_rank: u64 }        // 新:门控低秩维(KDA = 128;0 = Qwen 式 GDN,现有公式不变)
Indexer     { heads, key_heads, dim, compress, share_every, skip_offset,
              kpool: bool }           // 新:键池压缩(每 token 缓存 键 + 池化门;false = 只缓存压缩后的键,Qwen4)
MlaAttn     { q_rank, kv_rank, qk_nope_dim, qk_rope_dim, v_dim }   // qk_rope_dim 允许为 0(NoPE)
```

- **MLA 可以出现在混合排布里**:全注意力层走 `LayerShape::Mla`,线性层走 `LayerShape::Gdn`
  (`Shards::new` 的分支本来就是这样写的,只是 `validate` 一直拦着)。跨层共享 top-k 仍然只支持纯全注意力模型。
- `gate_rank > 0`(KDA):`GDN in` 的列数 = 2·Hk·Dk + Hv·Dv + Hv(β)+ 2·r(`f_a`、`g_a`),没有 Qwen 式的整份输出门 z;
  另有一个 `GDN gate`(Gemm m = 2·Hv·Dv,k = r,`f_b` + `g_b` 同输入同 k 合成一个)。
  `gate_rank = 0`:现有公式(2·Hk·Dk + 2·Hv·Dv + 2·Hv)与全部 Qwen 数字不变。
- `kpool = true`:indexer 缓存 = 2·dim + 1 / token(`cache_elems_in` 同步),并入 `QKV down` 的键侧列数多一份
  池化门投影(`kv_side_cols` = key_heads·dim + heads + key_heads·dim)。`kpool = false`:Qwen4 的 `dim ÷ compress` 不变。
  (实施后:缓存 = 2·dim / token,有效位不计;`Indexer` 算子按池读入,见 §8。)
- `mhc`:每层两个 Gemm(注意力块、MLP 块),m = streams·(streams + 2) = 24,k = streams·D = 16384,**每卡复制**
  (残差流在各卡都是完整的);没有模型级的汇合头(参考实现取平均)。
- 现有 13 个模型全部 `mhc = None`、`gate_rank = 0`、`kpool = false`,数值逐位不变。

## 3. 算子(每层)

| 层型 | 算子(TP=1 的形状) | 口径 |
|---|---|---|
| 共用 | `HC attn`(Gemm m = 24,k = 16384,类别 Residual)→ 注意力 → [MHA AR] → `HC ffn`(同形)→ FFN → [FFN AR] | 残差流的逐元素混合(pre / post / comb)与 Sinkhorn 迭代不单列算子 |
| KDA(34 层) | `GDN in`(m = 24,896 = 3×8192 + 128 + 128 + 64,k = 4096)→ `GDN gate`(m = 16,384,k = 128)→ `GDN core` → `GDN out`(m = 4096,k = 8192) | 核心沿用 GDN 的分块公式(块 64):状态大小、读写流量与 GDN 相同 —— 逐通道门控只多出逐元素运算 |
| MLA(11 层) | `QKV down`(m = 2048 + 288,k = 4096)→ `Q up`(m = 16,384,k = 1536)→ `KV up`(m = 32,768,k = 512)→ `Indexer q`(m = 4096,k = 1536)→ `Indexer`(h = 32,d = 128,n = ⌈ctx/4⌉)→ `Logit`(h = 64,d = 512)→ `Attend`(h = 64,d = 512,复用 latent)→ `OutProj`(m = 4096,k = 16,384) | 权重吸收形态(同 GLM-5.3);NoPE:Logit 与 Attend 的 d 都是 KV 秩 512 |
| FFN | 第 0–2 层稠密:`up+gate` / `down`(12288);第 3–44 层:`router`(m = 288)→ `experts`(288 × top-8,2048)→ `up+gate` / `down`(共享专家 2048) | 与 GLM-5.3 同一套 |

decode 同理:`Indexer Pre/Suf`、`Logit Pre/Suf`、`Attend Pre/Suf` 按两个窗口拆;稀疏注意力下窗口按 2048 封顶,
indexer 对全部 ⌈ctx/4⌉ 个池打分。TP 分片:`GDN in` / `GDN gate` / `GDN out` 按头,`Q up` / `KV up` / `OutProj` 按头;
`QKV down`(含 indexer 键侧三份投影)、`Indexer q`、`router`、`GDN in` 里的 `f_a` / `g_a`、两个 HC 投影与 KV cache 每卡复制。

算子数(TP=1):prefill = 1 + 3×8 + 31×10 + 11×14 + 1 = 490;decode = 3×8 + 31×10 + 11×17 + 1 = 522。

## 4. 口径变化

1. `validate` 不再拒绝「MLA + hybrid」;`mla.qk_rope_dim` 允许为 0(NoPE),`qk_nope_dim` 仍须 ≥ 1。
2. 新增校验:`mhc.streams ≥ 1`;`residual` 与 `mhc` 互斥(没有同时用两种残差的模型)。
3. `total_params` = 现有公式 + KDA 的低秩门(`2·Hv·Dv·r`)+ `L × 2 × streams·(streams+2) × streams·D`。
4. `kv_elems_per_token` 里 indexer 那一项在 kpool 下是 `2·dim + 1`(GLM-5.3-Flash:11 × 257;实施后去掉有效位 → 11 × 256,见 §8)。
5. `Op` 枚举不变(`Gdn` 的公式与驻留照旧),GenZ parity 28 组与现有 13 个模型的全部数字不变。
   (实施后 `Op::Attn` 多了一个 `kv_dim` 字段 —— 每个键读入的缓存元素数,见 §8;公式与全部现有数字不变。)

## 5. 假设与边界(写进 README)

- **只建文本模型**:视觉塔(0.56B)与 MTP 草稿层(7.4B)不计;官方「320B」含 MTP 层,本工具报 313.3B。
- **KDA 按 GDN 内核计**:状态矩阵 fp32 `[64,128,128]` / 层 / 序列(140.8 MiB)、prefill 块 64、decode 每步读写一次状态;
  逐通道遗忘门的逐元素运算、卷积权重与归一化不计;核心算力按模型精度峰值计(fp32 内核 → 下界)。
- **DSA**:indexer 对 ⌈ctx/4⌉ 个键池打分,池内加权平均(每 token 128 MAC)与 top-k 排序不计;
  尾池强制入选(≤ 3 个 token)忽略;prefill 按全窗口均匀计(因果掩码下实际约一半,同 GLM-5.3)。
- **mHC**:每块一个 Gemm;残差流混合的逐元素流量与 Sinkhorn 不计;权重在 checkpoint 里是 BF16,按所选精度计。
- **单一精度**:官方 FP8 checkpoint 里 33% 的激活权重(KDA、`kv_b`、indexer、lm_head)是 BF16;
  KV 精度 = 模型精度(SGLang 在 Blackwell / MI355X 用 fp8 KV,H100 / H200 用 bf16)。
- 不建模:EP、DP attention、PD 分离、MTP 投机解码;官方 1M 上下文在 UI 滑块(32K)与 analyzer 上限(256K)之外。

## 6. UI

- 模型概要:参数量 `313.32 G`、`KV / token` `8.25 KiB`(fp8;bf16 下 `16.50 KiB`)、`注意力` → `MLA 秩 1536/512`
  (title 写明 NoPE:每层只存 512 维 latent、没有 RoPE 键)、`层排布` → `11 全注意力 / 34 线性`
  (KDA 模型 title 改成「其余为 KDA(Kimi Delta Attention)…」)、`状态 / 序列` → `138.39 MiB`
  (fp8;bf16 下 `140.78 MiB` —— 卷积窗口跟随所选精度)、`专家` → `288 × top-8 + 1`、
  `激活权重 / token` → `2.19 GiB`(TP 8)、`稀疏注意力` → `预算 2048 token`(title 补键池压缩)、
  **新增 `残差` → `mHC 4 流`**(title 写明 4 条残差流、每块一个投影、Sinkhorn)。值一律保持短(侧栏 264 px,阈值 1.5 行)。
- 自定义模型编辑器的「沿用起点模型」提示:补 KDA 低秩门、NoPE、键池压缩与 mHC。
- 预设(已与用户确认:H100 8 卡一对):`GLM-Flash 8卡`(8K 输入 + 1K 输出)与 `GLM-Flash 32K`,都是 8×H100 · fp8 · TP 8 · batch 1。
  标签短写是因为全称 `GLM-5.3-Flash 8卡` 会把 chip 撑成两行(见 §8);完整模型名在 chip 提示与配置行里。

## 7. 验证

- `model.rs` 单测(逐值):闭式参数量 = 313,322,766,336,且「checkpoint 文本模型 − 闭式 = 22,784,830」
  (= 块_scale + 卷积核 + 归一化 / 小向量,< 0.01%);文本模型 + MTP = 320,778,593,630;
  常驻权重(逐算子,TP=1)= 参数量;TP 8 每卡 = 复制部分 + 其余 ÷ 8;每步激活权重 = 16,738,287,616;
  KV = 11 × 256 + 11 × 512 元素/token,窗口落在预算内时任意 tp 逐算子求和 = 闭式;状态 = 34 × (4 MiB + 144 KiB);
  层排布(全注意力 = 第 3、7、…、43 层,11 层都自带 indexer;稠密 3 / MoE 42);算子序列与计数;
  各投影在 TP 1 / 8 下的 (m, k);`Logit` 与 `Attend` 的 d 同为 512;`Indexer` 的 n = ⌈ctx/4⌉;
  `GDN gate` / `HC attn` / `HC ffn` 的形状与类别;稀疏预算封顶;现有模型不变(`every_builtin_model_closed_forms_match_operator_sums`)。
- `analyze.rs`:8×H100 · fp8 · TP 8 · 8K/1K 的报告(每卡权重、KV、状态、激活权重逐值);
  `Logit Pre` 的片外流量 = 11 × 2048 × 512、`Attend` 复用 latent、`Indexer Pre` 的 MACs = 32 × 2048 池 × 128 / 层、
  片外 = 8192 token × 256 元素 / 层;32K 上下文 TPOT 几乎不涨;非法字段(`mhc.streams = 0`、`residual` + `mhc`、
  `mla.qk_nope_dim = 0`)被拒绝且文案是中文;原先「MLA + hybrid 被拒」的用例改成合法变体。
- fmt / clippy(host + wasm32)零警告、`cargo test`、release 构建(根路径与 `/Analyzer/`)、
  Playwright 全量(写死的模型数 / 预设数同步),侧栏截图确认不折行。
- 全部通过(2026-12-08):workspace 测试 197 项;浏览器验收新增 `check_flash.cjs` 46 项 ×2,原有脚本不回归 —— 明细见 §8 末条。

## 7.1 公开实测锚点(SGLang cookbook,2026-12-07 抓取)

都是**带 MTP**(5 步 / top-1 / 6 草稿 token)的数字,只能折成「每步时长 = TPOT × 接受长度」再与本工具的 TPOT(不含投机)比:

| 硬件 | 配置 | 负载 | TTFT | TPOT | 折合每步 |
|---|---|---|---|---:|---:|---:|
| 8×H100(TP8 / EP8) | FP8 权重 · BF16 KV + TileLang · 模拟接受长度 3.0 | 8K / 1K,c1 | 345.66 ms | 4.37 ms | ≈ 13.1 ms |
| 8×H100 | 同上 | 8K / 1K,c16 | 3442.21 ms | 10.24 ms | ≈ 30.7 ms |
| 8×B200(TP8 / EP8) | 同上 | 8K / 1K,c1 / c16 | 352.45 / 2456.16 ms | 3.75 / 6.43 ms | ≈ 11.3 / 19.3 ms |
| 8×B300(TP8 / EP8) | 同上 | 8K / 1K,c1 / c16 | 230.34 / 1908.02 ms | 3.37 / 5.83 ms | ≈ 10.1 / 17.5 ms |
| 4×GB300(TP4 / EP1) | FP8 KV + TRT-LLM · `flashinfer_trtllm` MoE · 自然接受 ≈ 6 | 1K / 1K,c1 | 204.79 ms | 2.00 ms | ≈ 12.0 ms |
| 4×GB300 | 同上 | 8K / 1K,c1 | 237.02 ms | 1.95 ms | ≈ 11.7 ms |
| 4×GB300(TP4 / EP4) | 高吞吐(不开投机)· 1K / 256 | c16 / c64 / c256 | 586 / 1461 / 3913 ms | 11.51 / 18.36 / 37.69 ms | 同左 |

其它可对照的事实:cookbook 写明 FP8 KV 在 Blackwell / MI355X 是默认、H100 / H200 用 BF16 KV;同一块显存下 FP8 池的
token 容量约为 BF16 的 1.8×(每 rank 12.6M vs 7.0M);「This path requires NoPE MLA (`qk_rope_head_dim=0`,
`kv_lora_rank=512`)」;KDA 状态池与 KV 池分开(`--mamba-full-memory-ratio` 默认 0.25)。
技术报告 arXiv 2602.15763;博客 z.ai/blog/glm-5.3-flash。

## 7.2 分析结论(8×H100 · fp8 · TP 8,batch 1)

- 基线(8K 输入 + 1K 输出):TTFT 50.2 ms、TPOT 2.39 ms、418 tok/s、36.81 GiB(权重 36.72 + 状态 0.02 + KV 0.07),
  每卡余量 43 GiB;每卡每个解码步读 2.19 GiB 权重。**decode 里通信占 72%**(每层两次 AR,共 90 次;
  注意力块后与 MLP 块后各 45 次,每组 0.856 ms)——
  去掉通信每步只要 0.67 ms;其余是路由专家 12%(0.29 ms)、线性层与 MLA 层的投影 11%,
  稀疏注意力 + indexer 合计不到 1%(0.023 ms)。prefill 里路由专家 33%(16.6 ms)、两次 AR 25%、Head AG 4.6%、
  `GDN in` 7.7%(3.81 T MACs,计算受限)、**mHC 6.6%**(两个投影各 1.66 ms —— 贵的不是权重而是每个 token 读一遍
  16384 宽的拼接残差流:6.0 GiB / 种,decode 里只占 0.4%)。
- TP 少一半:decode 快得有限、prefill 慢得明显。H100 上 TP 4 → TPOT 2.24 ms(只快 6%:通信省 0.73 ms,
  但每卡权重读量从 2.19 GiB 涨到 4.10 GiB,多花约 0.6 ms)、TTFT 70 ms(+40%,算力减半);GH200 / MI325X 的
  decode 快 15% / 19%,prefill 慢约 30%;Blackwell 上带宽充足,TP 8 两个相位都更快。bf16 的 TP 16 → 3.93 ms
  (254 tok/s)。fp8 TP 2 放不下(146 GiB);bf16 TP 8 刚好放下(73.43 GiB,余量 6.41 GiB,328 tok/s);
  int4 TP 8 485 tok/s、TP 4 614 tok/s。
- 长上下文(DSA):32K → TTFT 173 ms、TPOT 2.41 ms(+0.8%);128K → 834 ms、2.49 ms(+4.0%);256K → 2.06 s、
  2.59 ms(+8.2%),KV 2.07 GiB/序列。decode 几乎不涨;prefill 里 indexer 的占比是二次项(8K 3% → 32K 8% →
  128K 25% → 256K 39%),但因为只有 11 层且每 4 个 token 一池,涨得比 GLM-5.3(256K 时 59%)慢。
- batch:4 → 1,214 tok/s,16 → 2,567,64 → 5,175,128 → 8,339,256 → 13,633 tok/s(KV 18.56 GiB + 状态 4.32 GiB,
  仍只用到 80 GiB 的 75% —— KV 每 token 才 8.25 KiB、状态每序列 138 MiB,显存几乎全是权重)。
- 硬件(TP 8):GH200 457 tok/s;B100 / GB200 946 tok/s(1.06 ms);MI300X 465、MI325X 476;A100 352;
  TPUv5p 393;TPUv6 单芯片放不下(36.72 GiB 权重)。
- 同硬件对照(8×H100 · fp8 · TP 8):Qwen4-35B-A3B 598 tok/s(1.67 ms)、Qwen3.8-27B 298(3.36 ms)、
  Llama-3.1-70B 182、405B 53;GLM-5.3 放不下。Flash 每卡每步读的权重(2.19 GiB)是 Qwen4 的 5 倍,
  每步却只慢 1.43 倍 —— 因为两者在 TP 8 下都被同一类开销卡住:Qwen4 的 decode 通信占 92%、Flash 72%、
  Qwen3.8 73%。batch 1 的 8 卡部署里,模型大小在通信面前是次要项。
- 对照公开实测(§7.1):cookbook 的 8×H100 TP8 / EP8、8K / 1K、c1、带 MTP,TPOT 4.37 ms × 模拟接受长度 3.0
  ≈ **每步 13.1 ms**,是本工具 2.39 ms 的 5.5 倍;按每 token 算是 229 tok/s(含投机的 3 倍)对 418 tok/s(不含投机)。
  差距落在工具不建模的地方:投机解码一步要校验最多 6 个草稿 token(专家读取成倍增加、KDA / DSA 走多 token 内核)、
  EP8 的专家 all-to-all、checkpoint 里仍是 BF16 的那 33% 激活权重与 BF16 KV,以及三种非 GEMM 内核
  (KDA 分块递推、DSA indexer 的打分 + top-k、mHC 的 Sinkhorn)—— 工具按峰值算力 / 带宽给它们记的是下界。
  B200 上同样的对照是 11.3 ms,对硬件表里最接近的 GB200 的 1.06 ms 约 10 倍:倍数比 H100 上的 5.5 倍更大,
  说明新一代硬件提速的主要是 GEMM,这些内核与通信没有按比例变快 —— roofline 在越新的硬件上越偏乐观。

## 8. 实施中与设计不同的地方

- **`Op::Attn` 多了 `kv_dim` 字段(每个键读入的缓存元素数)**:设计稿让键池缓存按 token 摊(`2·dim + 1` / token),
  可 `Indexer` 是打分时按池读入的 —— 逐算子求和对不上闭式。改成:闭式 = ⌈tokens / compress⌉ × compress × 2·dim
  (尾池按整池计),`Indexer` 的 `kv_dim = compress × 2·dim`(GLM-5.3-Flash:4 × 256 = 1024),其余 Attn 算子的
  `kv_dim` 就是 d。没有为它新增 `Op` 变体,也没有挪用 `hkv`;MACs 仍按 h·m·n·d。`ops.rs` 因此有一处改动,
  设计稿「`ops.rs` 不改」不再成立(只是字段与文档,公式不变)。
- **键池里的有效位不计**:参考实现每 token 另存 1 个有效位,设计稿的 KV 是 11 × 257 = 8,459 元素/token;
  实施按 11 × 256 + 11 × 512 = **8,448 元素/token**(bf16 仍是 16.5 KiB,README 的数不受影响)。
- **状态 / 序列跟随精度**:卷积窗口按所选精度计,fp8 预设下是 138.39 MiB(设计稿写的 140.8 MiB 是 bf16 口径);
  矩阵状态恒为 fp32。
- **预设标签短写**:chip 标签写成 `GLM-Flash 8卡` / `GLM-Flash 32K`。先按全称 `GLM-5.3-Flash 8卡` 实施并截图,
  发现它把 chip 从 28 px 撑到 43 px(其余 15 个都是单行),侧栏那一行比别的行高出一截;全称留在 chip 提示、
  配置行与模型下拉里。README 的预设表同步成短标签。
- **README 的 KV 列改一位小数**:目录守卫原来按整数 KiB 比对,20.625 KiB 的 Qwen4 一直靠四舍五入成「21 KiB」通过;
  GLM-5.3-Flash 的 16.5 需要小数,守卫改成「整数不带小数、否则一位小数」,两份 README 的 Qwen4 行随之改成 20.6 KiB
  (设计文档早就写的 20.6)。
- **`share_every` 的校验扩大到所有混合注意力模型**:MLA 可以进混合排布之后,原先只对「GQA + hybrid」成立的
  「跨层共享 top-k 不能用于混合注意力模型」现在按 `hybrid.is_some()` 判断。
- **验证数字**:workspace 测试 197 项(analyzer 120 + parity 1 + 目录 4 + web 72);clippy host + wasm32 零警告;
  浏览器验收新增 `/tmp/roofline_ui/check_flash.cjs` 46 项 ×2(根路径与 `/Analyzer/`),GLM-5.3 32 / Qwen4 24 /
  混合 32 / 原有 37 + 18 项不回归(三份脚本里的模型数 / 预设数断言同步成 15 / 16);release wasm 500,180 B
  (上一轮 503,316 B —— 多了一个模型反而小了 3 KB,是代码生成上的出入:diff 里删掉的 103 行都是就地替换)。
