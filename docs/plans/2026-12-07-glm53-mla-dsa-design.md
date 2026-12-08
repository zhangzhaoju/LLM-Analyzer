# GLM-5.3:MLA + DSA(跨层共享 indexer)+ 前 3 层稠密的 MoE — 设计文档

日期:2026-12-07
状态:已与用户确认(完整建模;两个 fp8 8 卡预设)
范围:`analyzer`(`model.rs` / `ops.rs` / `analyze.rs`)、`web`(`panels.rs` 概要、`presets.rs`、`editors.rs`)、两份 README
分支:`feat/glm53-mla-dsa`(基于 `main`)

## 1. 事实(三方核对)

`zai-org/GLM-5.3`(`model_type = glm_moe_dsa`,FP8 块量化 checkpoint,141 个 safetensors 分片):

| 来源 | 内容 |
|---|---|
| `config.json` | 隐维 6144、78 层(`mlp_layer_types` = 3 稠密 + 75 MoE,`first_k_dense_replace 3`);MLA:H 64、`q_lora_rank 2048`、`kv_lora_rank 512`、`qk_nope_head_dim 192`、`qk_rope_head_dim 64`、`qk_head_dim 256`、`v_head_dim 256`;MoE:256 专家 top-8 + 1 共享,专家中间维 2048,稠密 FFN 12288,sigmoid 路由(`routed_scaling_factor 2.5`);DSA:lightning indexer 32 头 × 128、`index_topk 2048`、`index_topk_freq 4`、`index_skip_topk_offset 3`、`indexer_types` = `FFFsssFsss…`(21 层 full + 57 层 shared);V 154880、不共享词嵌入;上下文 1,048,576;`num_nextn_predict_layers 1`(MTP,不计) |
| safetensors 形状 | `q_a_proj [2048,6144]`、`q_b_proj [16384,2048]`、`kv_a_proj_with_mqa [576,6144]`、`kv_b_proj [28672,512]`、`o_proj [6144,16384]`;`indexer.wq_b [4096,2048]`、`indexer.wk [128,6144]`、`indexer.weights_proj [32,6144]`(BF16);稠密层 `mlp.{gate,up,down}_proj [12288,6144]`;`experts.{gate,up,down}_proj [2048,6144] / [6144,2048]` 逐专家单独存、`mlp.gate [256,6144]`、`shared_experts` 中间维 2048;`indexer.*` 只出现在第 0、1、2、6、10、…、74 层(共 21 层) |
| 参考实现 | transformers `glm_moe_dsa`:注释写明「DeepSeek-V3 MLA + DSA indexer,加跨层 top-k 共享」——`indexer_types[layer] == "full"` 的层自己跑 indexer,`"shared"` 的层复用**上一个 full 层**的 top-k;indexer 的查询投影吃的是 Q 的低秩 latent(`wq_b(q_resid)`),键投影吃隐状态,32 个头的分数 ReLU 后按 `weights_proj` 加权求和再取 top-k |
| 论文 / 模型卡 | arXiv 2602.15763:「744B 参数(40B 激活),256 专家」;「MLA 的 576 维 latent KV cache」;「训练 / prefill 走 MHA 形态,把头维从 192 提到 256、头数减 1/3 来降解码算力」;DSA 让长序列注意力算力降 1.5–2×;MTP 训练时共享 3 层参数,接受长度 2.76。模型卡:1M 上下文,1 个 MTP 层 |

按形状逐项求和(主模型 78 层):注意力 165,019,648/层 × 78 = 12.87B、indexer 9,371,648/层 × 21 = 0.20B、
稠密 FFN 226,492,416 × 3 = 0.68B、MoE 9,702,998,016/层 × 75 = 727.72B、词嵌入 + lm_head 1.90B
= **743,375,831,040**(= 官方「744B」)。再加上归一化(1.19M)与 MTP 层(9,952,886,784 + 归一化)
恰好等于 checkpoint 全部张量之和 753,329,940,480。每个 token 实际读到的权重 = **40,297,758,720**(= 官方「40B 激活」)。

## 2. 数据模型

```
ModelConfig {
  …, moe: Option<MoeConfig>, sparse_attn: Option<SparseAttn>,
  mla: Option<MlaAttn { q_rank, kv_rank, qk_nope_dim, qk_rope_dim, v_dim }>,   // 潜在注意力
}
MoeConfig  { experts, top_k, expert_dim, shared_expert_dim,
             shared_expert_gate: bool,     // 新:路由 Gemm 是否多一列(Qwen4 有,GLM 没有)
             dense_layers: u64 }           // 新:前 k 层是稠密 FFN(first_k_dense_replace)
Indexer    { heads, key_heads, dim, compress,
             share_every: u64,             // 新:每 N 层重新选一次 top-k(index_topk_freq)
             skip_offset: u64 }            // 新:开头 N 层各带一个 indexer(index_skip_topk_offset)
SparseAttn { budget_tokens, indexer }
```

MLA 模型里 `num_key_value_heads` 不参与 KV 公式(潜在向量全头共享,相当于 MQA),`head_dim` = `qk_head_dim` 256 只作展示。
现有 12 个模型 `mla = None`、`dense_layers = 0`;Qwen4 的 indexer 是 `share_every = 1, skip_offset = 0`
(每个全注意力层都自带),GenZ parity 与 Qwen4 的全部数字不变。

## 3. 算子(每层)

MLA 两个相位都按**权重吸收形态**计(SGLang 的 DSA 内核就是这样:`flashmla_sparse` prefill 与 `flashmla_kv` decode
都直接吃 576 维的压缩 KV,不先把 latent 展开成每头的 K / V):

| 块 | 算子 | 口径(TP=1) |
|---|---|---|
| 投影 | `QKV down`(Gemm m = 2048 + 576 [+ 160],k = 6144) | `q_a_proj` + `kv_a_proj_with_mqa` 同输入、TP 下同是每卡复制,合成一个;indexer 层再加 `wk` 128 列 + `weights_proj` 32 列 |
| | `Q up`(Gemm m = 16384,k = 2048) | `q_b_proj`,按头分片 |
| | `KV up`(Gemm m = 28672,k = 512) | `kv_b_proj`:每查询每头既做「q_nope · W_UK」(吸收,192 × 512)又做「u · W_UV」(回投,256 × 512),MACs 合计恰为 m × k |
| indexer(仅 21 层) | `Indexer q`(Gemm m = 4096,k = 2048)→ `Indexer`(`Op::Attn{Logit, h = 32, d = 128, hkv = 1}`) | 查询投影吃 Q 的低秩 latent,所以不能并进 `Q up`(那个按头分片);对全部上下文 token 打分(compress = 1) |
| 核心 | `Logit`(`Op::Attn{Logit, h = 64, d = 576, hkv = 1}`) | 分数 = q̂(512)· c_kv + q_rope(64)· k_rope;**w = 每个被选 token 的 576 维 latent** |
| | `Attend`(`Op::Attn{Attend, h = 64, d = 512, hkv = 1}`,新驻留 `w_on = true`) | 输出 = Σ p · c_kv;latent 已由 `Logit` 读入并留在片上,**不出片外、也不重复计 KV** |
| 输出 | `OutProj`(Gemm m = 6144,k = 16384) | — |
| FFN | 第 0–2 层:`up+gate` / `down`(稠密 12288);第 3–77 层:`router`(m = 256)→ `experts` → `up+gate` / `down`(共享专家 2048) | 与 Qwen4 同一套 MoE 口径 |

decode 同理(`n = batch`),`Indexer Pre/Suf`、`Logit Pre/Suf`、`Attend Pre/Suf` 按 input / output 两个窗口拆,
窗口按预算封顶(2048)。

## 4. 口径变化

- **KV cache(闭式)**:MLA 每 token 每层 = `kv_rank + rope` = 576 个元素,indexer 键 128 个元素只算 21 个 indexer 层:
  `78 × 576 + 21 × 128 = 47,616` 元素/token = **93 KiB/token**(bf16)。
- **TP 下 KV 与降维投影每卡复制**:潜在向量必须整份在每张卡上(各卡只持有自己那部分头),所以 MLA 的
  `kv_elems_per_card` **不随 tp 缩小** —— 这是 MLA 与 GQA 在 TP 下的本质区别(实践中靠 DP attention 分摊,不建模)。
  按头分片的只有 `Q up`、`KV up`、`OutProj`。
- `Op::kv_elems` 改为「本次调用从**片外**读到的 KV」:驻留片上的 w(`w_on`)不计。GQA / 混合 / Qwen4 的 Attn 算子
  `w_on` 恒为 false,数值不变;MLA 的 `Attend` 复用 latent,不计。「闭式 = 逐算子求和」的不变量因此对 GLM 在任意 tp 下成立。
- `total_params` 改为逐层累加(注意力按层型、FFN 按稠密 / MoE),结果对现有 12 个模型逐位不变。
- 新增 `ModelConfig::indexer_layers()`(自带 indexer 的层数)与 `has_indexer(layer)`;`validate` 增加
  `mla.*`、`moe.dense_layers < 层数`、`indexer.share_every ≥ 1`,并拒绝 MLA 与混合注意力同时设置。

## 5. 假设与边界(写进 README)

1. **吸收形态**:prefill 也按吸收形态计(与 DSA 稀疏内核一致)。非吸收的 MHA 形态在长序列 prefill 里 FLOPs 更少
   (阈值约 400 个被选 token),但 DSA 内核为了只读 576 维 latent 不走那条路。
2. **indexer**:21 层各选一次 top-k,其余 57 层复用 —— 只算 21 层的打分;top-k 选择本身(排序 / 归约)不计。
3. **prefill 的 KV 读**按每层一遍计(与 GenZ / Qwen4 同口径);稀疏内核实际按查询块各取各的 top-k,读得更多。
4. FP8 块量化的缩放因子(+0.024%)、归一化、RoPE 不计;**MTP 层(≈ 9.95B)不计**。
5. KV cache 精度 = 模型精度。SGLang 实际自动选:Blackwell 上 `fp8_e4m3`、Hopper 上 `bf16`。
6. 只建模 TP:不建模 DP attention、EP、PD 分离与投机解码;专家流量仍是均匀路由上界。

## 6. UI

- 模型概要新增「注意力」行(仅 MLA 模型):`MLA · 秩 2048 / 512`,title 解释 576 维 latent 与 TP 下每卡复制;
  「专家」行的 title 补「前 3 层是稠密 FFN」;「稀疏注意力」行在跨层共享时显示 `预算 2048 token · 21 层 indexer`。
- 预设加两个(共 14,2×7):「GLM-5.3 8卡」(8×GH200 · fp8 · TP8 · 8K 输入 + 1K 输出,对应官方推荐的
  8×H200 FP8 部署;内置表里 GH200 是 H200 级的 144 GiB 卡)与「GLM-5.3 32K」。
- 编辑器继承提示加 MLA 与稠密首层两项。
- README:目录表 13 行、预设 14 个、建模假设加 MLA / DSA 两行、脚注 ⁵。

## 7. 验证

- 单测:参数量 743,375,831,040、激活权重 40,297,758,720、KV/token 47,616 元素、indexer 层数 21 与逐层判定、
  算子序列计数(78 层 MLA、21 个 `Indexer`、3 个稠密 FFN 层)、稀疏预算封顶、`Attend` 不重复计 KV 且不出片外、
  KV 闭式 = 逐算子求和(tp = 1 / 8)、TP8 每卡权重 94,297,718,784(复制部分不缩小)、现有 12 个模型数字不变、validate 拒绝路径。
- fmt / clippy(host + wasm32)零警告;Playwright 新增 GLM-5.3 验收脚本,原有脚本不回归。

## 7.1 公开实测锚点(SGLang cookbook,2026-12-07)

SGLang 的 GLM-5.3 cookbook(基准配置 `H200 · default · fp8 · low-latency · single`:`--tp 8`、EAGLE/MTP 5-1-6、
`--mem-fraction-static 0.8`,随机输入 / 输出 8192 / 1024,sglang `main @ 20a491d1d311`):

| 并发 | TTFT(P50) | TPOT(P50) | 每 GPU 吞吐 | 每用户交互速度 |
|---|---|---|---|---|
| 1 | 780 ms | 3.71 ms | 252 tok/s | 269.5 tok/s |
| 16 | 5499 ms | 14.2 ms | 920 tok/s | 70.4 tok/s |

速度是在 `SGLANG_SIMULATE_ACC_LEN = 3.5` 下量的(实测接受长度 3.496 / 3.476),即**每个解码步 ≈ 13 ms、出 3.5 个 token**。
其他事实:KV cache dtype 自动选(Blackwell `fp8_e4m3`、Hopper `bf16`);BF16 版(`zai-org/GLM-5.3-BF16`,约 1.5 TB)
单机只放得下 8×B300,8×H200 / 8×B200 / 4×GB300 要多机(2×8×H200 或 2×8×B200,TP16);实验性的 NVFP4 版只把
路由专家量化到 4 bit(约 0.45 TB),4×GB300 TP4 可单机。我们按张量形状算的 bf16 权重 1,384.6 GiB 与「约 1.5 TB」吻合。

对照我们的 roofline(8×GH200,fp8,TP 8,8K 输入 + 1K 输出,batch 1,无投机):每步 4.24 ms = 236 tok/s,
其中 70% 是每层两次 AllReduce(GenZ 的集合通信模型在 TP 8 下每个 AR ≈ 19 µs),路由专家 13%。
把 MTP 折成「每步处理 序列数 × 6 个草稿 token」再比:并发 1(每步 6 个 token)我们 6.87 ms,
实测 3.71 ms × 3.496 ≈ 13.0 ms/步,快 1.9×;并发 16(每步 96 个 token)我们 24.1 ms,
实测 14.2 ms × 3.476 ≈ 49.4 ms/步,快 2.0×。差的是 roofline 不建模的部分:78 层每步上千个小 kernel 的
发射开销、投机解码的额外验证流量。TTFT 我们 87 ms、实测 780 ms(实测含调度与分块 prefill)。
结论与 Qwen3.8 / Qwen4 一致:roofline 是上界。

## 7.2 分析结论(8×GH200 · fp8 · TP 8,batch 1)

- 基线(8K 输入 + 1K 输出):TTFT 87.2 ms、TPOT 4.24 ms、236 tok/s、88.23 GiB(权重 87.82 + KV 0.41),
  每卡每个解码步读 5.97 GiB 权重。decode 里通信 70%、路由专家 13%、`QKV down` 6%(降维投影每卡复制,
  是 MLA 在 TP 下特有的那份固定开销);prefill 里路由专家 33%、两次 AR 36%。
- 长上下文(DSA):32K → TTFT 323 ms、TPOT 4.25 ms(+0.3%);128K → 1.79 s、4.30 ms;256K → 5.05 s、
  4.38 ms(+3.3%),KV 11.67 GiB/序列。decode 几乎不涨,但 **prefill 里 indexer 的占比随上下文飙升**
  (8K 3% → 32K 14% → 128K 42% → 256K 59%):它给全部查询 × 全部 token 打分,是二次项。
- batch:4 → 677 tok/s,16 → 1,430(路由专家 61%),48 → 2,508,128 → 4,921 tok/s(KV 52 GiB,已用到 144 GiB 的 97%;
  8K 上下文下 KV 上限约 137 个序列)。
- 硬件 / 精度:B100 / GB200 474.5 tok/s(2.11 ms),MI300X 241 tok/s;bf16 权重 1,384.6 GiB,
  TP 8 的 GH200 / B100 放不下,MI325X(256 GiB)放得下(198 tok/s);int4 TP 4 的 GH200 355 tok/s、
  TP 8 的 H100 258 tok/s(44 GiB);H100 的 fp8 放不下(87.8 GiB > 80 GiB,与 cookbook 只列 H200 及以上一致);
  GH200 bf16 TP 16 141 tok/s(通信占 78%,TP 越多越亏)。
- 同硬件对照:Qwen4-35B-A3B 614 tok/s、Llama-3.1-405B(稠密)69 tok/s。GLM-5.3 激活权重是 Qwen4 的 6.5 倍,
  每步只慢 2.6 倍;相对 405B 稠密模型每步快 3.4 倍。

## 8. 实施中与设计不同的地方

- **共享专家门**:设计稿的数据模型没写路由的列数。实施时 Qwen4 的路由多一列(`shared_expert_gate [1, D]`)
  而 GLM-5.3 没有,于是加了 `MoeConfig.shared_expert_gate`(Qwen4 = true,GLM = false),路由 Gemm 的
  m = E + 1 或 E。
- **每卡激活权重是 6.41B 元素**,不是设计阶段手算的 8.89B:共享专家的中间维和 FFN 一样按 TP 分片,
  手算时错把它当成了每卡复制。单测按逐算子求和钉住 6,412,959,744。
- **「闭式 = 逐算子求和」的适用范围**:只在窗口落在预算内时成立(超出预算后算子只读预算内的 token,
  缓存却存整个上下文);MLA 特有的一点是在任意 **tp** 下都相等(KV 每卡复制、`Attend` 不重复计)。
  设计稿 §7 的措辞「任意窗口」不对,代码注释已写清。
- **`Indexer q` 单列成算子**:它的查询投影吃 Q 的低秩 latent(k = Q 秩)、每卡复制,不能并进按头分片的
  `Q up`;键投影与头权重(k = 隐维)并进 `QKV down`。两个相位的 indexer 片段收成 `push_indexer`。
- **模型概要的文案**:设计稿写的 `MLA · 秩 2048 / 512` 与 `预算 2048 token · 21 层 indexer` 在 264 px 的
  侧栏里都折行了(截图才发现 —— 验收脚本的折行阈值当时写成 2.2 行,恰好漏掉两行的情况)。改成
  `MLA 秩 2048/512`,indexer 层数拆成单独一行「indexer 层 21 / 78」;阈值收紧到 1.5 行并覆盖 dt。
- **`Op::kv_elems` 的语义**改为「本次调用从片外读到的 KV」(驻留片上的 w 不计)。现有模型的 Attn 算子
  `w_on` 恒为 false,数值不变;新增一条覆盖全部内置模型的不变量测试(权重和 = 参数量、KV 闭式 = 逐算子求和)。
- **顺手修了 README 两处早就过时的句子**:「不建模 MoE」(Qwen4 那轮起就不对了)与 roadmap 里没勾选的
  「MoE 算子」;现在写的是不建模专家 / 流水线并行、DP attention、投机解码(含 MTP)等。
- **验证数字**:workspace 测试 187 项(analyzer 110 + parity 1 + 目录 4 + web 72);clippy host + wasm32 零警告;
  浏览器验收 `/tmp/roofline_ui/check_glm.cjs` 32 项 ×2(根路径与 `/Analyzer/`),Qwen4 24 / 混合 32 / 原有 37 + 18
  项不回归(两份脚本里的模型数 / 预设数断言同步成 14);release wasm 503 KB(README 的「≈500 KB」不变)。
