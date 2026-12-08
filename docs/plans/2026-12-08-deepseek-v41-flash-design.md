# DeepSeek-V4.1-Flash:CED 编码器-解码器 + CSA2 压缩稀疏注意力 + Engram 记忆 + mHC — 设计文档

日期:2026-12-08
状态:已与用户确认(完整建模;8×H100 TP 8 一对预设;Engram 表放主机内存),已实施(§7.2 分析结论、§8 实施偏差)
范围:`analyzer`(`units.rs` 新增 `Format`;`ops.rs` 的流量 / `roofline.rs` 的计时多一个按张量角色取精度的入口;`model.rs` / `analyze.rs`;`ops.rs` 的 `Op` 枚举不变)、`web`(`panels.rs` 概要、`summary.rs`、`presets.rs`、`editors.rs`)、两份 README
分支:`feat/dsv41-flash`(从 `main` 706a04c 起)

## 0. 已确认的选择(AskUserQuestion,2026-12-08)

1. **建模深度 = 完整建模**(§2–§3 全部)。简化方案(40 层按普通 MLA + DSA 计)被否:prefill 会贵一倍、
   KV/token 会大 22 倍,与论文口径对不上。
2. **预设 = 8×H100 TP 8 一对**(`DS-V4.1 8卡` 8K/1K + `DS-V4.1 32K` 32K/1K,fp8、batch 1),与 GLM-Flash 预设同硬件可对照。
3. **Engram 表放主机内存**(vLLM / SGLang 的默认 `cpu_offload`、论文的 RDMA 预取,同 Qwen4 n-gram 表的先例):
   参数量 551.88 G(官方「552B backbone」)+ 主机内存一行;常驻的做法写进 README 的部署说明。

## 1. 事实(三方核对)

`deepseek-ai/DeepSeek-V4.1-Flash`(2026-09-10;`-1017` 是只换权重的更新,`text_config` 相同;
`model_type = deepseek_v41`,`DeepseekV41ForCausalLM`,transformers 5.6.0;量化 `fp8` 块 [32, 32]、缩放 ue8m0、
`expert_dtype fp4`;MIT 许可;48 个 safetensors 分片、96,085 个张量,文本模型 501.4 GB):

| 来源 | 内容 |
|---|---|
| `config.json`(text_config) | V 129280、D 5120、40 层、H 64 × 512(其中 RoPE 64)、`q_lora_rank 1280`、`o_lora_rank 1024`、`o_groups 8`、`kv_lora_rank`(键 / 值潜向量)512、`sliding_window 128`;`compress_ratios` = `[0, 0, 2 × 18, 1 × 20]`(另 3 个 MTP 层)、`kv_source_layer_ids [2, 8, 14, 20]`、`index_source_layer_ids [2, 8, 14, 20, 24, 28, 32, 36]`、`index_n_heads 32`、`index_head_dim 128`、`index_topk 512`、`candidate_source_layer_id 20`、`candidate_topk_blocks 2048`、`candidate_block_size 8`、`compress_rope_theta 160000`;MoE:全部 40 层,384 路由专家 top-6 + 1 共享,中间维 2304,`swiglu_limit 10`,`sqrtsoftplus` / `noaux_tc`、`routed_scaling_factor 1.5`;**mHC**:`hc_mult 4`、`hc_sinkhorn_iters 20`;**Engram**:`engram_layer_ids [1, 14]`、表 384,006,168 / 384,016,682 行 × 256、n-gram 阶 {2, 3, 4}、8 个哈希头、压缩词表 99,090;DSpark 3 块(草稿,不计);上下文 1,048,576(YaRN × 16);视觉塔 32 块 / 1024(不计) |
| safetensors 形状 | 注意力(每层):`wq_a [1280, 5120]`、`wq_b [32768, 1280]`、`wkv [512, 5120]`、`wo_a [8192, 4096]`(FP8;= 8 组 × `[1024, 4096]` 块对角)、`wo_b [5120, 8192]`、`attn_sink [64]`、`q_norm [1280]` / `kv_norm [512]`;压缩器(第 2 / 8 / 14 层):`wkv` / `wgate [512, 5120]`、`norm [512]`,第 20 层只有 `wkv` + `norm`;indexer:`wk [128, 512]`、`k_norm [128]`(只在 2 / 8 / 14 / 20)、`wq_b [4096, 1280]`(8 个 indexer 层)、`weights_proj [32, 5120]`(8 层,BF16);MoE:`experts.N.{w1,w3} I8 [2304, 2560]`(FP4 打包)+ `scale E8M0 [2304, 160]`、`w2 I8 [5120, 1152]` + `scale [5120, 72]`,共享专家 FP8 `[2304, 5120]` / `[5120, 2304]`,`ffn.gate [384, 5120]` + `bias` / `bias_vl`;`hc_{attn,ffn}_fn [24, 20480]`(F32)+ `_base [24]` + `_scale [3]`;Engram(第 1 / 14 层):`embed.weight [384M, 256]`(FP8)+ `embed.scale [rows, 8]`(E8M0)、`wkv [25600, 6144]`(FP8)、`q_weight` / `k_weight [4, 5120]`;`embed` / `head [129280, 5120]`(BF16) |
| 参考实现(官方 `inference/model.py`、`engram.py`、`convert.py`;SGLang `deepseek_v4.py` / `dsv41_sparse.py` / `engram.py`) | ① **注意力**:`qr = q_norm(wq_a(x))`、`q = wq_b(qr)`(64 头 × 512,末 64 维 RoPE);每个 token 过 `kv_norm(wkv(x))` 得 512 维潜向量(RoPE 末 64 维),进本层 128 长的 FP8 环形缓存;压缩比 > 0 的层再读共享的压缩 KV(只有 `kv_source` 层经压缩器生成:比 1 → `norm(wkv(x))`,比 2 → `wkv` / `wgate` 对 2 个连续 token 做 softmax 门控池化),indexer 键 = `k_norm(wk(潜向量))`(RoPE 末 64 维,FP4);indexer 用 FP4 查询(32 头 × 128,来自 `wq_b(qr)`)对全部可见压缩位置打分(ReLU × `weights_proj(x)` 的头权重,求和),第 20 层另选 2048 块 × 8 的候选池,第 24 / 28 / 32 / 36 层只在候选池里打分;取 top-512;`sparse_attn(q, [窗口 KV; 压缩 KV], attn_sink, idxs)`,每头输出是 512 维潜向量(末 64 维逆 RoPE);`wo_a` 按组块对角(`einsum "bsgd,grd->bsgr"`:每组 8 头 × 512 → 1024),`wo_b` 8192 → 5120。② **Engram**(第 1 / 14 层,块之前):3 阶 × 8 头 = 24 行 × 256 查表 FP8(行跨 TP 分片,查完 all-reduce),`wkv [25600, 6144]` 给出每条残差流一份键(4 × 5120)+ 一份共享值(5120),门 = `sigmoid(copysign(sqrt(dot), dot))`,dot 是流与 `q_weight·k_weight·键` 的归一化内积,输出 `h + 门 × 值`。③ **mHC**:与 GLM-5.3-Flash 同款(拼接流 20480 → `hc_fn [24, 20480]` → pre / post / comb,Sinkhorn 20 次;Single-Pass 只是把输入混合系数挪到上一块,部署内核融合,算子数不变)。④ **TP**(`convert.py` 与 SGLang 一致):`embed` / `head` 按词表、`wq_b` 按头、`wo_a` 按组、`wo_b` 按组(行并行)、`attn_sink` / `weights_proj` 按头分片;路由专家按专家序号分片(EP 式),Engram 表按行分片;`wq_a`、`wkv`、压缩器、indexer `wk` / `wq_b` / `weights_proj`(SGLang 是 `ReplicatedLinear`)、路由门、共享专家(引擎按中间维分片)、mHC、Engram `wkv` 每卡复制 |
| 模型卡 / 论文(arXiv 2609.19969)/ 部署资料 | 「552B backbone parameters and 196B of Engram memory, 8B active per prompt token and 16B per output token」;**CED**(因果编码器-解码器,20 + 20 层):解码器的全局 KV 由编码器末层隐状态投影而来,prefill 只跑编码器;解码器靠 **SWA Bounded Replay** 只重放提示的最后 128 个 token(SGLang `--enable-decoder-swa-bounded-replay`,vLLM `decoder_replay`);**CSA2**:Full / Reindex / Reuse 三种模式,编码器压缩比 2(第 2 / 8 / 14 层 Full,其余 Reuse)、解码器压缩比 1(第 20 层 Full,24 / 28 / 32 / 36 Reindex,其余 Reuse);**分层 indexer**:候选池 2048 块 × 8 = 16,384 个位置;主 KV **FP4**(E2M1,每 16 通道一个 E4M3 缩放)、SWA 窗口 KV 保持 FP8、indexer 键 MXFP4 → 全局 KV **890 B/token**(约为 V4-Flash 的 1/4);Reuse 模式层 prefill 15 个 / decode 11 个内核;Engram 推理时从主机内存按 RDMA 预取 |

**参数核算(闭式,只算矩阵)**:每层注意力 126,615,552(`wq_a` 6.55M + `wq_b` 41.94M + `wkv` 2.62M + `wo_a` 33.55M + `wo_b` 41.94M);
压缩器:比 2 的三层各 5,242,880(`wkv` + `wgate`)、第 20 层 2,621,440;indexer:Full 层各 5,472,256
(`wq_b` 5.24M + `wk` 0.066M + `weights_proj` 0.164M)、Reindex 层各 5,406,720;每层 FFN 13,626,900,480
(路由门 1.97M + 共享专家 35.39M + 384 × 35.39M);mHC 983,040 / 层;Engram `wkv` 157,286,400 / 模块。
文本模型矩阵合计 **551,880,228,864**(官方「552B backbone」),加两张 Engram 表 196,613,849,600 = **748,494,078,464**。
checkpoint 文本模型(逻辑元素,不含缩放)− 闭式 = **606,320**(归一化 / 路由偏置 / sink / `hc_base` / `q_weight`,< 0.0001%)。

每个 token 读到的权重:**decode 16,129,982,464**(含 lm_head 0.66B、不含词嵌入查表;官方「16B」);
**prefill 7,577,960,448**(编码器 20 层的注意力 + MoE + mHC,另加第 2 / 8 / 14 层的压缩器与 indexer 投影;官方「8B」)。

**混合精度**:路由专家 MXFP4(543.58B 元素 → 271.8 GB + 缩放 E8M0 每 32 个元素 1 B → 17.0 GB = **288.8 GB**);
Engram 表 FP8 + 每 32 个元素 1 B 缩放 → **202.8 GB**;注意力 / 共享专家 / 路由门 / Engram `wkv` FP8 5.1B;词嵌入 + lm_head 1.32B BF16;
mHC 0.039B F32;FP8 权重的 [32, 32] 块缩放 5.0M 元素(不计)。

**KV / 状态(闭式,整机口径)**:主 KV 每 token = 第 2 / 8 / 14 层各 512 ÷ 2 + 第 20 层 512 = 1,280 个元素;
indexer 键 = 3 × 128 ÷ 2 + 128 = 320 个;合计 **1,600 个元素 / token**。按 checkpoint 格式:主 KV 每 16 个元素一个缩放
(0.5625 B/元素 → 720 B)+ indexer 键 MXFP4(0.53125 → 170 B)= **890 B/token**,与论文一致。
每层另有一个 128 token 的滑动窗口环形缓存:40 × 128 × 512 = **2,621,440 个元素 / 序列**(不随上下文增长;
官方 FP8 → 2.5 MiB,本工具按 KV 格式 → 1.41 MiB)。

**TP 8 · fp8(专家固定 FP4)每卡权重** = 专家 288.8 / 8 = 36.10 GB + 其余 1.79 GB(每卡复制的 0.86 GB:wq_a / wkv /
压缩器 / indexer 投影 / 路由门 / mHC / Engram `wkv`;分片的 0.93 GB:wq_b / wo_a / wo_b / 共享专家 / 词嵌入 / lm_head)
= **37.89 GB(35.29 GiB)** —— Engram 表在主机;若常驻则 64.42 GB(59.99 GiB)。H100 80 GB 两种都放得下。

## 2. 数据模型

```
units.rs
  Format { bits: Bits, scale_block: u64 }     // 新:一种存储 / 计算格式。bits 给每元素字节数基数与算力折算;
                                              //     scale_block > 0 = OCP MX 微缩放:每 scale_block 个元素再摊 1 字节缩放
                                              //     (fp4 + 32 → 17/32 B/元素;fp4 + 16 → 9/16;fp8 + 32 → 33/32)
  Formats { dense: Format, experts: Format, kv: Format }   // 新:一次分析里三个张量角色实际用的格式
                                              //     (dense = 所选精度;experts / kv = 模型钉死的 checkpoint 格式,否则也是所选精度)

ModelConfig {
  …, mla: Option<MlaAttn>, sparse_attn: Option<SparseAttn>, moe: Option<MoeConfig>,
  mhc: Option<ManifoldHyperConnections>,
  ced: Option<CausalEncoderDecoder>,          // 新:因果编码器-解码器(prefill 只跑编码器,解码器重放尾部)
  engram: Option<EngramConfig>,                // 新:n-gram 条件记忆(wkv 投影在加速器上;表在主机或常驻)
}
MlaAttn     { q_rank, kv_rank, qk_nope_dim, qk_rope_dim, v_dim,
              kv_up: bool,                     // 新:false = 没有 kv_b,键与值都是 kv_rank 维潜向量(RoPE 在潜向量末尾),`Attend` 的 d = kv_rank
              out_rank: u64, out_groups: u64 } // 新:分组低秩输出 wo_a [G·r, H·Dq/G] + wo_b [D, G·r];out_rank = 0 = 稠密 o_proj
SparseAttn  { budget_tokens, indexer, window: u64, csa2: Option<Csa2> }   // window:滑动窗口 token 数(0 = 没有)
Csa2        { compress: u64, decoder_compress: u64,   // 压缩比:编码器 2、解码器 1(没有 CED 时两者须相等)
              kv_layers: &'static [u64],              // 生成压缩 KV 与 indexer 键的层(Full):[2, 8, 14, 20]
              index_layers: &'static [u64],           // 自带 indexer 的层(Full + Reindex):[2, 8, 14, 20, 24, 28, 32, 36]
              candidates: u64,                        // Reindex 层的候选池(位置数;0 = 全量打分)
              kv_format: Option<Format> }             // None = 跟随所选精度;V4.1:{ Fp4, scale_block 16 }
Indexer     { …, key_format: Option<Format> }         // 新:indexer 键缓存的格式(只用于容量闭式;V4.1:{ Fp4, 32 })
MoeConfig   { …, expert_format: Option<Format> }      // 新:路由专家的格式(None = 跟随所选精度;V4.1:{ Fp4, 32 })
EngramConfig { layers: &'static [u64], table_elems: u64, table_format: Format, on_host: bool,
               cols: u64, wkv_out: u64 }             // V4.1:[1, 14]、196,613,849,600、{ Fp8, 32 }、6144、25600
CausalEncoderDecoder { decoder_layers: u64, replay_tokens: u64 }   // V4.1:20、128
```

- **`kv_up = false` 的 MLA**:`QKV down` 的列数 = Q 秩 + KV 秩(没有追加的 RoPE 键:RoPE 在潜向量末 64 维);
  `Q up` 列数 = H ×(nope + rope)= 64 × 512;没有 `KV up`;`Logit` 与 `Attend` 的 d 都是 KV 秩;`OutProj` 换成分组低秩两个 GEMM。
  现有两个 MLA 模型 `kv_up = true`、`out_rank = 0`,数值逐位不变。
- **CSA2**:`has_indexer(layer)` 看 `index_layers`,`is_kv_source(layer)` 看 `kv_layers`(须是 `index_layers` 的子集);
  层 `l` 的压缩比 = `l < ced.decoder_layers` 时 `compress`、否则 `decoder_compress`(没有 CED 时一律 `compress`),
  只对压缩比 > 0 的层读压缩 KV(第 0 / 1 层只有滑动窗口)。不在 `kv_layers` 的 indexer 层是 Reindex:有 `Indexer q` / `Indexer`,
  没有 `Compress` / `Indexer k`;`candidates > 0` 时 `Indexer` 的 n 封顶在候选池。其余层(Reuse)没有任何 indexer 算子。
- **KV 闭式**:`kv_elems_per_token` = Σ_{kv_layers}(KV 秩 + indexer 维)÷ 压缩比 = 1,600;
  `kv_elems_per_card` = Σ_{kv_layers} ⌈窗口 token ÷ 压缩比⌉ ×(KV 秩 + indexer 维)(尾组按整组计;潜向量全头共享,TP 下每卡整份复制)。
  字节 = 主 KV 元素 × `kv_format` + indexer 键元素 × `indexer.key_format`(各自 `Format::bytes_ratio`)。
  **滑动窗口不算 KV,算状态**:`state_bytes_per_seq` += 层数 × 窗口 × KV 秩 × `kv_format`(每卡整份)。
- **格式**:`ModelConfig::formats(bits) -> Formats` 是唯一真源:dense = 所选精度;experts / kv 取模型钉死的格式。
  参数量仍是元素数(与精度无关);`host_weight_bytes` / `kv_bytes_per_token` / `state_bytes_per_seq` 内部按 `formats` 换算。
- **Engram**:`wkv` 是一个每卡复制的 GEMM(m = `wkv_out`,k = `cols`),计入参数量与每步读量;查表不计 MACs。
  表在主机(`on_host`)时元素数进 `host_weight_bytes`(同 Qwen4 的 n-gram 表),常驻时进参数量与每卡权重(TP 按行分片)。
- **CED**:prefill 里 `layer ≥ decoder_layers` 的层只处理 `min(S, replay_tokens)` 个 token;但 `kv_layers` 里的解码器层(第 20 层)
  的 `Compress` / `Indexer k` 仍处理全部 S 个 token(全局 KV 由编码器输出投影而来,每个提示 token 都要一份)。decode 不变。

## 3. 算子(每层,TP = 1 的形状)

| 层型 | 算子 | 口径 |
|---|---|---|
| 共用 | `HC attn`(24 × 20480)→ 注意力 → [MHA AR] → `HC ffn` → `router`(384)→ `experts`(384 × top-6,2304)→ `up+gate` / `down`(共享 2304)→ [FFN AR] | mHC、MoE 与 GLM-5.3-Flash 同一套;专家的字节与算力按 `expert_format`(MXFP4),其余按所选精度 |
| Engram(第 1 / 14 层,块之前) | [Engram AR](6144 元素 / token,TP > 1 时)→ `Engram wkv`(m = 25,600,k = 6,144) | 行分片查表后的 all-reduce 与每卡复制的 `wkv`;查表、门控与 Sinkhorn 不单列 |
| SWA-only(第 0 / 1 层) | `QKV down`(1792 = 1280 + 512,k = 5120)→ `Q up`(32,768 × 1280)→ `Logit` → `Attend` → `OutProj a` × 8(各 1024 × 4096)→ `OutProj b`(5120 × 8192) | 没有 KV 升维;`Logit` / `Attend` 只读窗口 |
| 编码器 Full(第 2 / 8 / 14 层) | 同上,另在 `Q up` 后:`Compress`(1024 = `wkv` + `wgate`)→ `Indexer k`(128 × 512,k = 潜向量)→ `Indexer q`(4096 × 1280)→ `Indexer`(h = 32,d = 128) | 压缩 KV 与 indexer 键在本层生成、全局共享 |
| 编码器 Reuse(第 3–7 / 9–13 / 15–19 层) | 同 SWA-only,但 `Logit` / `Attend` 读 窗口 + 共享压缩 KV | 没有 indexer 算子 |
| 解码器 Full(第 20 层) | `QKV down` → `Q up` → `Compress`(512)→ `Indexer k` → `Indexer q` → `Indexer`(全部可见位置)→ `Logit` → `Attend` → `OutProj a/b` | 压缩比 1:全局 KV 由编码器末层隐状态投影 |
| 解码器 Reindex(第 24 / 28 / 32 / 36 层) | `QKV down`(1792 + 32,`weights_proj`)→ `Q up` → `Indexer q` → `Indexer`(候选池内)→ `Logit` → `Attend` → `OutProj a/b` | 复用第 20 层的压缩 KV 与键 |

窗口(`S` = 序列长度,`r` = 本层压缩比,`W` = 128,`B` = 512):

- `Logit` / `Attend` 的 n(h = 64,d = 512):prefill = min(⌈S/r⌉, B) + min(S, W)(r = 0 时只有窗口);
  decode `Pre` = min(⌈in/r⌉, B) + min(in, max(W − out, 0)),`Suf` = min(⌈out/r⌉, B) + min(out, W)
  (窗口是最近 W 个 token:输出不足 W 时由输入补齐)。KV 读入按 `kv_format` 计字节;`Attend` 复用 `Logit` 读入的潜向量。
- `Indexer` 的 n:Full 层对**全部**可见压缩位置打分(不受预算限制):prefill ⌈S/r⌉(因果掩码下实际约一半,同 GLM-5.3),
  decode `Pre` ⌈in/r⌉ + `Suf` ⌈out/r⌉;Reindex 层(`candidates` > 0)封顶在候选池 16,384;键读入 128 维 × `kv_format`
  (indexer 键的真实格式是 MXFP4,块 32;流量按 `kv_format` 计,差 6%,只影响一个可忽略的流)。
- `Compress` / `Indexer k` 的 n:prefill = S(解码器层也是 S,见 §2),decode = 1(比 2 的压缩器实际每 2 步出一条,这里按每步计)。
- CED:解码器层的 `QKV down` / `Q up` / `Indexer q` / `Logit` / `Attend` / `OutProj` / FFN / mHC / AR 在 prefill 里 n = min(S, 128)。
- `OutProj a` 推 G(每卡 G′ = ⌈G/tp⌉)个同名 GEMM(m = out_rank,k = 每组输入 = H′ × 512 ÷ G′):块对角按单个 GEMM 计 MACs 会多算 8 倍,
  拆成每组一个则 MACs、权重、激活读量三项都精确。`OutProj b` 行并行(k = G′ × 1024),输出即 MHA AR 的输入。
- TP 分片:`Q up` / `OutProj a` / `OutProj b` 按头(组),`Indexer q`(SGLang `ReplicatedLinear`)、`QKV down`(含 `weights_proj`)、
  `Compress`、`Indexer k`、`router`、两个 HC 投影、`Engram wkv` 与 KV cache 每卡复制;专家按 `experts ÷ tp`(专家序号分片在均匀路由下
  的期望读量与按中间维分片相同,沿用 `Experts` 算子的 ⌈Dm/tp⌉ 表示);共享专家按中间维分片(引擎做法;官方最小实现是每卡复制)。

算子数(TP = 1,prefill,8K):1 + 40 × 9(HC ×2 + QKV down + Q up + Logit + Attend + OutProj a×8 算 8 + OutProj b … 见实施)——
实施时以单测钉死逐层序列,这里不预估。

## 4. 口径变化

1. `validate`:`mla.kv_up = false` 时 `v_dim` 可以等于 KV 秩(不参与形状);`out_rank > 0` 须 `out_groups ≥ 1` 且 `tp ≤ out_groups`;
   `csa2` 须配 `mla`(`kv_up = false`)与 `indexer`;`kv_layers ⊆ index_layers`、层号都小于层数;`window ≥ 1`、压缩比 ≥ 1;
   `candidates` 为 0 或 ≥ `budget_tokens`;`ced`:1 ≤ `decoder_layers` < 层数、`replay_tokens ≥ 1`;
   `engram.layers` 都小于层数、表元素数与两个维 ≥ 1;`expert_format` 须配 `moe`。
2. `total_params`:CSA2 模型按层型逐层求和(注意力 + 压缩器 + indexer)+ FFN + mHC + Engram `wkv`(+ 常驻表)+ 词嵌入 × 2。
3. `kv_elems_per_token` / `kv_elems_per_card`:CSA2 按 `kv_layers` 与逐层压缩比(§2);`state_bytes_per_seq` 加滑动窗口环形缓存。
4. `Formats`:新类型;`Op` 枚举不变。`Op::offchip_bytes` / `total_bytes` 与 `roofline::cost` 多一个带 `Formats` 的入口
   (`_with` 后缀,旧签名保留为「三个角色都是所选精度」的薄封装)—— GenZ parity 28 组与现有 15 个模型的全部数字不变。
5. `Report` 新增 `host_weight_bytes` 已有;`active_weight_bytes` / `weight_bytes` 按角色格式换算。UI 的精度一行注明钉死的格式。

## 5. 假设与边界(写进 README)

- **只建文本模型**:视觉塔(约 0.48B)与 DSpark 草稿头(3 块、128 专家,约 14B FP4)不计;官方「552B」= 文本模型矩阵(含 Engram `wkv`)。
- **prefill 用 Decoder SWA Bounded Replay**:解码器 20 层只处理最后 128 个 token(论文 §3.2.2、SGLang / vLLM 的部署路径);
  精确重建要跑 20 × 128 = 2,560 个 token,prefill 约多 20%。编码器 SWA Bounded Replay(前缀缓存命中时)不建模 —— 工具本来就不建前缀缓存。
- **分层 indexer**:Reindex 层只在 16,384 个候选位置里打分;候选块选择、top-k 排序、块内 max 不计。
  prefill 的 indexer 按全窗口均匀计(因果掩码下实际约一半)。
- **压缩 KV 与窗口**:压缩器的池化(每层每 2 个 token 一次 softmax 加权,128 维)不计;decode 的 `Compress` / `Indexer k` 按每步计。
  窗口在 decode 的输出段不足 128 时由输入段补齐;`Pre` / `Suf` 的压缩段各自封顶(两个窗口都超预算时最多多算一倍,绝对量可忽略)。
- **Engram**:查表不计 MACs;表在主机时不占加速器显存(同 Qwen4),主机 ↔ 设备的传输与门控的逐元素运算不计;
  `wkv` 每卡复制(SGLang `ReplicatedLinear`)。n-gram 哈希与素数分桶不计。
- **mHC**:同 GLM-5.3-Flash(每块一个 GEMM,逐元素混合与 Sinkhorn 不计);权重在 checkpoint 里是 F32,按所选精度计。
- **混合精度**:路由专家固定 MXFP4、KV 固定 FP4(+ 缩放)—— 这两处是 QAT 训练出来的格式,不随所选精度变;其余权重按所选精度。
  FP4 专家的算力按 fp4 峰值(0.25× bf16)计:Blackwell / MI355X 有原生 MXFP4 矩阵乘,Hopper 上要反量化成 FP8 再算
  (H100 / H200 / GH200 的专家 GEMM 实际慢一倍),roofline 在 Hopper 上偏乐观。FP8 权重的 [32, 32] 块缩放(5.0M 元素)不计。
- **单一 TP**:不建 EP、DP attention、CP、PD 分离、DSpark 投机解码;官方 1M 上下文在 UI 滑块(32K)与 analyzer 上限(256K)之外。

## 6. UI

- 模型概要:参数量 `551.88 G`(表在主机;常驻则 `748.49 G`)、`KV / token` `890 B`(钉死的 fp4 口径;选 bf16 也是 890 B)、
  `注意力` → `MLA 秩 1280/512`(title:64 头 × 512,键与值都是 512 维潜向量,没有 KV 升维;输出投影 8 组 × 1024 的低秩)、
  **新增 `层排布` → `编码 20 / 解码 20`**(CED;title 写明 prefill 只跑编码器、解码器重放最后 128 个 token)、
  `状态 / 序列` → `1.41 MiB`(滑动窗口环形缓存;title 改成按模型描述)、`专家` → `384 × top-6 + 1`(title 注明路由专家固定 MXFP4)、
  `激活权重 / token`(每卡)、`稀疏注意力` → `128 窗 + 512 条`(title:压缩 KV 与 indexer 键只在第 2 / 8 / 14 / 20 层生成、跨层共享,
  Reindex 层只在 16,384 个候选位置里打分)、`残差` → `mHC 4 流`、`indexer 层` → `8 / 40`、`每卡权重`、`主机内存` → `188.8 GiB`(Engram 表)。
  值一律保持短(侧栏 264 px,阈值 1.5 行)。
- 摘要文本:`状态` 一行的说明按模型改(没有线性层时写「滑动窗口环形缓存」);`主机` 一行按模型写表的名字
  (Engram 哈希表 / n-gram 嵌入表);新增一行 `格式`(有钉死格式时):
  「格式    路由专家 / KV 缓存 钉在 checkpoint 格式(不随所选精度);其余按所选精度」。
- 自定义模型编辑器的「沿用起点模型」提示:补 CED、CSA2(压缩比 / 层表 / 候选池)、分组低秩输出、Engram 与钉死的格式。
- 预设(待确认):`DS-V4.1 8卡`(8K 输入 + 1K 输出)与 `DS-V4.1 32K`,8×H100 · fp8 · TP 8 · batch 1;标签短写是因为全称会把 chip 撑成两行。

## 7. 验证

- `model.rs` 单测(逐值):闭式参数量 = 551,880,228,864(主机表)/ 748,494,078,464(常驻),「checkpoint − 闭式 = 606,320」写进注释;
  每步激活权重(TP = 1)= 16,129,982,464;prefill 编码器每 token 7,577,960,448;KV = 1,600 元素 / token、fp4 格式 890.0 B(bf16 也是 890.0 B:钉死);
  `kv_elems_per_seq(8192, 1024)` = 23,040 个条目 × 640 = 14,745,600;窗口状态 = 40 × 128 × 512 元素;层排布(kv 源 = 2 / 8 / 14 / 20,
  indexer 层 = 2 / 8 / 14 / 20 / 24 / 28 / 32 / 36,压缩比 0 / 2 / 1);算子序列与计数(逐层型);各投影在 TP 1 / 8 下的 (m, k);
  CED:8K 时解码器层 n = 128 而第 20 层 `Compress` n = 8192,128 token 的提示两者相等;`Indexer` 的 n(Full:⌈S/2⌉ 与 S;Reindex:封顶 16,384);
  `Logit` 的 n(编码器 640、解码器 640、SWA-only 128);`Format::bytes_ratio`(fp4+32 = 17/32、fp4+16 = 9/16、fp8+32 = 33/32);
  常驻权重(TP=1)= 参数量;TP 8 每卡 = 复制部分 + 其余 ÷ 8;`experts` 的字节数 = 543,581,798,400 × 17/32;
  现有模型不变(`every_builtin_model_closed_forms_match_operator_sums`)。
- `analyze.rs`:8×H100 · fp8 · TP 8 · 8K/1K 的报告(每卡权重 37,888,262,144 B = 35.29 GiB、KV、状态、激活权重逐值);
  `Logit Pre` 的片外流量按 `kv_format`、`experts` 的 MACs 按 fp4 折算;32K 上下文 TPOT 几乎不涨;
  非法字段(`csa2` 不配 `mla`、`kv_layers` 越界或不是 `index_layers` 的子集、`tp > out_groups`、`candidates` 在 0 与预算之间、
  `ced.replay_tokens = 0`)被拒绝且文案是中文;parity 与现有模型的报告逐位不变。
- `web`:`inherited_features` 列出 CED / CSA2 / Engram;摘要含「格式」行;预设测试。
- fmt / clippy(host + wasm32)零警告、`cargo test`、release 构建(根路径与 `/Analyzer/`)、Playwright 全量(写死的模型数 / 预设数同步),
  侧栏截图确认不折行。—— 全部通过,见 §8。

## 7.1 公开实测锚点(2026-12-08 抓取)

| 来源 | 配置 | 负载 | 数字 |
|---|---|---|---|
| SGLang 博客(LMSYS,2026-11-05,8×H200 1P1D:prefill TP4 / CP4 / EP4,decode TP4 / DP4 / EP4;DSpark 5 token 块;decode 侧 Engram 主机表)| 基线(commit d0a7565,8K 分块,不开 bounded replay)| 65,536 输入 + 512 输出,共享前缀 50% / 70% / 90%,并发 4–32 | TTFT 6,245(50% / c4)→ 1,368 ms(90% / c8);TPOT 2.27–3.17 ms/token;prefill 侧 profile:indexer 39%、MoE 18%、NCCL 18% |
| 同上 | 合并优化(16K 分块 + 三个 indexer 优化 + MoE reduce-scatter + bounded replay)| 同上 | TTFT 1,876(50% / c4)→ 1,104 ms(90% / c16);TPOT 2.36–4.80 ms/token;E2E −15% ~ −64% |
| vLLM recipe(`recipes.vllm.ai`,vLLM 0.31)| H200 TP4,Engram `cpu_offload`,`--kv-cache-dtype fp8` | — | 每卡常驻权重 81.2 GiB、KV 38.5 GiB(约 20M token);checkpoint 511 GB(476 GiB):专家 259.5 GiB、Engram 183.1 GiB、FP8 6.9 GiB、缩放 21.9 GiB |
| 同上 | Blackwell TP2 / DEP、MI355X(TP2 默认 offload;TP4 常驻 47.2 GiB / rank)、MI300X TP4 offload | — | 都把 Engram 表放主机;GB200 NVL4 一盘 768 GB TP4 放得下 |
| DGX Station(GB300,TP1)| Engram 189 GiB + 60 GiB 专家在主机 | 单流 | 90.5 tok/s( prose)|
| 技术报告 | — | — | 890 B/token 全局 KV;8B prefill / 16B decode 激活;Reuse 层 15 / 11 个内核;上下文 4K → 1M 的 decode FLOPs 只涨 1/4 |

对照口径:SGLang 的 TPOT 含 DSpark(每步 5 个草稿 token、接受长度取决于负载),本工具不含投机;H200 在硬件表里用 GH200 近似
(同 HBM3e 4.8 TB/s、同 FP8 算力,144 GiB 对 141 GB)。

## 7.2 分析结论(8×H100 · fp8 · TP 8)

- **8K / 1K、batch 1**:TTFT 34.9 ms、TPOT 2.20 ms、455 tok/s;每卡 35.30 GiB(权重 35.29 GiB / 状态 1.41 MiB / KV 7.82 MiB),
  主机 188.83 GiB(Engram 表),每步读 2.12 GiB。
- **decode**:通信 69%(80 次 AllReduce 各 761 µs —— 每层注意力块与 MLP 块各一次;每卡复制的 indexer 与 Engram wkv 不引入
  额外的 score / 表 通信,Engram AR 只有 38 µs × 2)、路由专家 7%(每步 564 MB MXFP4)、`QKV down` 4.6%、`Engram wkv` 3.9%。
  TP 8 把 288.8 GB 的专家切到每卡 36 GB,代价是每层两次 AR —— 与 GLM-5.3-Flash 同一个格局。
- **prefill**:路由专家 34.5%(12 ms,读 40.9 GiB:编码器每层 8192 token 命中全部 384 个专家的 1/8 切片)、通信 22%
  (AR 2 × 3.85 ms + Head AG 1.9 ms)、`Engram wkv` 7.5%、mHC 投影 5.4%、`QKV down` 4.5%;indexer 只有 0.4%。
- **长上下文**:32K → TTFT 111 ms、TPOT 2.20 ms(KV 28.68 MiB);256K → TTFT 1.18 s 里 indexer 36%、TPOT 2.21 ms(KV 约 0.22 GiB)
  —— 每 token 890 B 的 KV 加上 512 条的预算封顶,decode 几乎不随上下文变。
- **batch 256**:13.7 ms/步、18,716 tok/s(decode 里专家 71%:384 个专家全被命中,每卡读 36 GB)。
- **bf16**:TTFT 58.9 ms、TPOT 2.67 ms、36.96 GiB —— 只有非专家、非 KV 的 1.79 GB 翻倍,专家与 KV 钉死。
- **放不放得下**:TP 4 69.78 GiB 放得下,TP 2 138.75 GiB 放不下(每卡复制部分 0.86 GB 不随 TP 缩小)。
- **对照公开实测**:SGLang 8×H200 1P1D(decode TP4 / DP4 / EP4 + DSpark)的 TPOT 2.27–3.17 ms/token 与本工具 2.20 ms(TP 8、
  无投机)同一量级;它的 TTFT 6,245 ms 是 65K 输入、50% 共享前缀、并发 4、8K 分块的端到端数字,本工具单请求 65K / 512 在
  8×GH200 上 156 ms(不建分块、PD 分离与排队);它的 prefill profile 里 indexer 占 39%,本工具 8–12%(65K)—— 候选块选择、
  top-k 排序与内核开销不在模型里。vLLM recipe(H200 TP4,Engram `cpu_offload`)每卡常驻 81.2 GiB,本工具 TP 4 在 GH200 上
  69.8 GiB:差值是本工具不计的 DSpark 草稿头 / 视觉塔 / 块缩放 / BF16 张量。

## 8. 实施偏差(相对 §1–§6)

1. **prefill 每 token 激活 = 7,577,960,448**(§1 的 7,579,308,608 多算了 1.35M):闭式 = 20 × (126,615,552 + FFN 13,626,900,480
   + mHC 983,040) + 3 × (压缩器 5,242,880 + indexer `wk` 65,536 + `wq_b` 5,242,880 + 头权重 163,840)。
2. **TP 8 每卡权重 = 37,888,262,144 B = 35.29 GiB**(§1 估的 39.07 GB 把词嵌入 / lm_head 按 bf16 算了;本工具全部按所选精度)。
3. **算子数(TP 1)**:prefill 788、decode 875 —— 每层基础 19 / 21 个(HC ×2、QKV down、Q up、Logit[Pre / Suf]、Attend[Pre / Suf]、
   OutProj a 按组 8 个、OutProj b、FFN ×4;TP > 1 时 OutProj a 每卡 ⌈8/tp⌉ 个,再加 MHA AR / FFN AR),
   KV 源层 +4 / +5(Compress、Indexer k、Indexer q、Indexer[Pre / Suf]),Reindex 层 +2 / +3,Engram 层 +1(TP > 1 再 +1 个 AR),首尾各 +1。
4. **`Indexer` 的键读入按 `kv_format`(fp4 + 1/16)而不是 `key_format`(MXFP4,1/32)**:流量口径统一走 `kv_format`,
   `key_format` 只用于容量闭式(890 B 里的 170 B);两者差 6%,只影响一个占总时间 < 1% 的流。
5. **`Format::label()`** 统一后缀「+缩放」(`fp4+缩放`),块大小写进 title / README;设计稿里的 `fp4+mx` 对 1/16 的主 KV 不准确。
6. **摘要的「格式」行**最终是「路由专家 / KV 缓存 钉在 checkpoint 格式(不随所选精度);其余按所选精度」(§6 的草案更短);
   **「主机」行**按模型写表名(Engram 哈希表 / n-gram 嵌入表),不再写「n-gram 表等」。
7. **README 目录守卫**:KV/token 不足 1 KiB 的模型按字节写(`890 B`),守卫按同一规则生成期望值。
8. **预设 chip** 标签「DS-V4.1 8卡」「DS-V4.1 32K」单行(18 个 chip 都是 28 px)。
9. **体积**:release WASM 518,195 B(上一版 500,180 B,+3.6%),仍在 1 MB 门槛内。
10. **验证**:fmt / clippy(host + wasm32,`-D warnings`)零警告;workspace 测试 213 项(analyzer 135 + parity 1 + 目录守卫 4 + web 73;
    parity 28 组不动,现有 15 个模型的数字逐位不变);release 构建根路径与 `/Analyzer/` 各跑一遍浏览器验收:
    新增 `check_v41.cjs` 47/47,原有 37 + 18 + 32 + 24 + 32 + 46 项不回归。
