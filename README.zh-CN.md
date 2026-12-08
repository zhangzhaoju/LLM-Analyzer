<div align="center">

# LLM Roofline Analyzer

**LLM 推理性能建模**

<p>
  <a href="README.md">English</a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-4f8ef7.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-stable-dea584.svg?logo=rust)](https://www.rust-lang.org)
[![WebAssembly](https://img.shields.io/badge/WASM-no%20backend-654ff0.svg)](https://webassembly.org)
[![Leptos](https://img.shields.io/badge/UI-Leptos%200.8-ff8f17.svg)](https://leptos.dev)
[![GenZ parity](https://img.shields.io/badge/GenZ%20parity-max%200.01%25-3aa89b.svg)](#精度--genz-parity)

<img src="docs/images/screenshot.png" alt="LLM Roofline Analyzer 截图" width="880">

*选定模型、芯片与并行策略——即刻得到 TTFT、TPOT、吞吐、显存,以及时间花在哪里的
屋顶线视角。每次改动微秒级全量重算,零服务器。*

</div>

---

## 目录

- [为什么做这个](#为什么做这个) · [功能](#功能) · [架构](#架构)
- [建模原理](#建模原理) · [精度](#精度--genz-parity)
- [内置目录](#内置目录) · [精度档位](#精度档位) · [预设场景](#预设场景)
- [建模假设](#建模假设) · [快速开始](#快速开始)
- [诚实的局限](#诚实的局限) · [FAQ](#faq) · [Roadmap](#roadmap)
- [贡献](#贡献指南) · [许可与致谢](#许可与致谢)

## 为什么做这个

回答"Llama-3.1-70B 在 8 卡 Ascend 910C 上能跑多快"不该需要一台集群、一套 profiler
或一周时间。[GenZ/ECHELON](https://github.com/astra-sim/GenZ-LLM-Analyzer)(Georgia Tech,
ICCAD'26)证明了**解析式**屋顶线模型——不模拟、不跑 kernel——就能把批量推理延迟预测
到与真实硬件相差百分之几。本项目把该建模核心移植为**纯 Rust**,并以纯静态 Web 应用
交付:所有参数都是信号,任何改动微秒级重算整个模型,任何数据都不出浏览器。

两个 crate,数学和框架之间没有中间层:

- `crates/analyzer` —— 建模核心,**零依赖**。`ModelConfig` × `NpuSpec` × `Analysis`
  → `Report` 的纯函数,可在 host 上直接跑测试。
- `crates/web` —— 渲染它的 Leptos 0.8 CSR 应用,产物只有 **≈500 KB** 的 WASM。

## 功能

- **指标卡**:TTFT、TPOT(单 token 生成延迟)、解码吞吐、每卡显存(权重/KV/循环状态
  拆分 + OOM 判定)
- **Roofline 图**(log-log):算子强度(FLOP / **片外**字节)vs 可达吞吐;算子按耗时定
  气泡大小、按 Prefill/Decode 相位着色。图中按算子计算精度绘制屋顶线，混合精度专家有单独标注。强度只计片外
  流量,不会有气泡浮在片外屋顶的上方
- **逐算子分解**:双面板独立量程堆叠柱(prefill 与 decode 量级可差数十倍)+
  可折叠明细表(每个算子的 MACs / 字节 / 耗时 / 受限类型)
- **KV 增长曲线**:每卡需求(权重 + KV,混合模型另含固定的循环状态)随上下文增长,
  容量线与超限红区一目了然
- **混合注意力(Gated DeltaNet + 全注意力)**:Qwen3.8-27B 逐层建模 —— KV cache 只算
  16 个全注意力层,48 个 GDN 层持有固定的 fp32 循环状态,`GDN in / core / out`
  作为算子出现在每张图与明细表里
- **完全 what-if**:任意模型架构、任意硬件规格、fp32→int2 精度、TP 1/2/4/8;
  自定义编辑不污染内置表
- **MoE、稀疏注意力、门控残差**:Qwen4-35B-A3B 逐块建模 —— 256 个路由专家 top-8
  (一个解码步只读它命中的专家)+ 1 个共享专家、2048 token 的稀疏注意力预算与
  indexer、超连接混合器单列一类算子、20B 的 n-gram 表按主机内存计
- **MLA + DSA**:GLM-5.3(743.4B 参数、每 token 读 40.3B)按权重吸收形态建模 —— KV cache
  每层每 token 只存一份 576 维的潜在向量,且在 TP 下**每卡复制**;DeepSeek 稀疏注意力
  (DSA)的 indexer(top-2048)只在 78 层里的 21 层运行,其余 57 层复用它的选择;
  前 3 层稠密 FFN、后 75 层 MoE
- **KDA + NoPE-MLA 混合排布**:GLM-5.3-Flash 逐层建模 —— 45 层里 34 层是 Kimi Delta
  Attention(带低秩门控的 delta 规则,每序列 140.8 MiB 的固定 fp32 状态),11 层是不带
  RoPE 的 MLA(KV cache 每层每 token 只存一份 512 维潜在向量,外加键池 indexer 的缓存,
  合计每 token 16.5 KiB);流形约束超连接(mHC)单列一类算子;288 个路由专家 top-8
- **CED + CSA2 + Engram**:DeepSeek-V4.1-Flash 是 40 层的因果编码器-解码器(20 编码 +
  20 解码),逐层建模 —— prefill 只跑编码器,解码器层只重放提示的最后 128 个 token;
  注意力读 128 token 的滑动窗口 + 分层 indexer 选出的 512 条压缩条目(4 层生成共享的
  压缩 KV,8 层跑 indexer,其中 4 层只在 16,384 个候选位置里打分);KV cache **钉在
  checkpoint 的 FP4 格式**上(每 token 890 B,与论文一致),384 个 MXFP4 路由专家
  (top-6)同理;196.6B 条目的 Engram 表(188.8 GiB)按主机内存计
- **一键预设**:十八种真实部署形态(70B 8×H100、405B 8×B100、Qwen3.8-27B 混合注意力、
  Qwen4-35B-A3B MoE、GLM-5.3 8×GH200、GLM-5.3-Flash 8×H100、DeepSeek-V4.1-Flash
  8×H100、int4 量化、32K 长上下文、batch 64……)一次点击切换
- **复制摘要**:一个按钮把当前配置与指标变成纯文本,直接粘进 issue 或聊天窗口
- **即时一切**:无请求、无 loading;每次改动微秒级重建模型(滑块 / 下拉即时,
  数字框在失焦或回车时提交)

## 架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│ crates/analyzer — 零依赖建模核心(纯 Rust)                             │
│                                                                      │
│   model.rs      算子图:ModelConfig → prefill_ops / decode_ops         │
│   roofline.rs   逐算子代价  T = max(C/(FLOPS·eff), M/(BW·eff))        │
│   comm.rs       环形 AllReduce / AllGather                           │
│   analyze.rs    聚合 → Report(TTFT/TPOT/吞吐/显存/逐算子明细)          │
│   units.rs      单位制与精度乘数(唯一真源)                            │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │  crates/web — Leptos 0.8 CSR
┌────────────────────────────────┴─────────────────────────────────────┐
│   state.rs      全局信号(模型 / 系统 / 规模 / 精度 / TP)               │
│   panels.rs     顶栏与左栏控件       presets.rs   一键预设              │
│   charts/*.rs   ECharts option(roofline / 分解 / KV 增长)             │
│   summary.rs    文本摘要            clipboard.rs 剪贴板(wasm FFI)       │
└────────────────────────────────┬─────────────────────────────────────┘
                                 │  trunk build --release
┌────────────────────────────────┴─────────────────────────────────────┐
│   crates/web/dist/ — index.html + wasm(≈500 KB)+ js + css + 字体       │
│   纯静态文件:随处部署;浏览器内计算,数据不出本机。                     │
└──────────────────────────────────────────────────────────────────────┘


### 一个仓库里的两套分析器

上面的 Web 应用只跑在 `crates/analyzer` 上。2026-12-08 起,仓库还合入了另一套独立的引擎
[LLM-Analyzer](https://github.com/zhangzhaoju/LLM-Analyzer):命令行工具 `genz`(根 crate,`src/`,JSON API)、
PyO3 扩展(`bindings/`)、保持 GenZ 导入路径与 pandas 表结构的 Python 包(`python/`)、Streamlit 前端
(`Website/`)、示例 notebook,以及 ASTRA-sim / SCALE-Sim / AIConfigurator / CUDA 的适配器。它的内核
(`crates/genz-core`)是整份 GenZ 的 Rust 重写 —— 88 个模型(MHA / GQA / SWA / MoE / Mamba)、
DP / CP / EP / PP 分组、PD 分离、MTP、并行搜索 —— 与 `crates/analyzer` **没有共享代码**。两者在共有的
模型上数值一致(TTFT 到 1e-7、TPOT 差 ≤ 0.06%、权重与 KV 逐值相同;见
`docs/plans/2026-12-08-upstream-crosscheck.md`)。

```bash
cargo build --release -p llm-analyzer          # → target/release/genz
./target/release/genz --json '{"model":"meta-llama/Llama-3.1-8B","stage":"prefill","system_name":"H100_GPU","input_tokens":2048,"Bb":1,"tensor_parallel":1}'
```

它自己的 README 原样保留在 [`docs/llm-analyzer.md`](docs/llm-analyzer.md),验证方法在
[`VALIDATION.md`](VALIDATION.md)。Web 应用仍是主要界面;Web 不建模的功能(PD 分离、投机解码、
专家 / 流水 / 数据并行)走命令行版。
```

端到端数据流:

```text
ModelConfig + NpuSpec + Analysis
          │
          ▼
  prefill_ops / decode_ops        展开成算子序列(已按 TP 分片)
          │
          ▼
  roofline::cost(op)  +  comm::sync_time_s(op)
          │        T = max(t_compute, t_memory, t_comm)
          ▼
  accumulate()                    按 (算子名, 相位) 聚合
          │
          ▼
  Report { ttft_ms, tpot_ms, decode_throughput_tps, weight_bytes, kv_bytes,
           kv_bytes_per_seq, total_bytes, mem_size_bytes, fits_in_memory, per_op[] }
          │
          ├──▶ fmt::*           → 指标卡
          ├──▶ charts/roofline  → log-log 散点 + 屋顶线
          ├──▶ charts/breakdown → 双面板堆叠柱
          └──▶ charts/kv_growth → 每卡显存曲线
```

## 建模原理

每层分片后的每个算子按折减屋顶线计时代价:

```text
t_compute = MACs × C_mult / (FLOPS/2) / eff_compute
t_memory  = Σ bytes(a, w, o) / BW(在片上则用片上带宽,否则用片外) / eff_mem
t_comm    = 环形集合通信时间 / eff_comm          (仅 Sync 算子)

T_op = max(t_compute, t_memory, t_comm)

AllReduce(环形)= 5µs + 2(N−1)·latency + 2(N−1)·(M/N)/icn_bw
```

`FLOPS/2` 是把峰值 FLOP/s 换成峰值 MAC/s(1 MAC = 1 乘 + 1 加),
`C_mult` 是下表的精度乘数。

- Prefill 展开为 GEMM 形状(计算受限);decode 展开为 GEMV 形状(访存受限),
  按 input + output 全上下文读 KV
- 精度从两处生效:计算乘数(bf16=1 / fp8=0.5 / int4=0.25)抬高屋顶;
  内存乘数(每元素 2B / 1B / 0.5B)压低流量
- 单位制(GenZ 带宽/容量用二进制前缀、FLOPS 用 SI)集中在一个模块换算,
  杜绝 SI/二进制混算错位
- 每个算子在构造时就被打上**类别**(`Embedding` / `QKVO` / `Attention` / `FFN` /
  `Comm`),图表层不需要再靠算子名去猜

完整推导与设计记录见 [`docs/plans/`](docs/plans/)。

## 精度 —— GenZ parity

建模核心(屋顶线计时、环形 AllReduce/AllGather、精度乘数、TP 分片算子图)为 GenZ
的忠实移植。每次 `cargo test` 都会核对 **28 组**由真实 GenZ 工具链生成的金标准:

```text
parity: 28 cases, max rel err ttft=0.0000 tpot=0.0001 weights=0.0000 kv=0.0000
```

这行是测试自己打印的 —— 用 `cargo test -p analyzer --test parity -- --nocapture` 才能看到。

sub-byte 精度要有自己的用例 —— 光靠 `bf16`/`fp8` **测不出**截断类 bug:这两档的
每元素字节数是整数,而 `int4` 是 0.5 B、`int2` 是 0.25 B。除了 fixture 里的 `int4`
各行,还有一条专门的测试把一个 `int4` 用例按完整精度钉在**真实 GenZ 输出**上:

```text
GenZ   Latency 28.116893275897436 ms   Weights 3578.5 MiB   KV 72.0 MiB
Rust   Latency 28.116893275897429 ms   Weights 3829.0 MiB   KV 72.0 MiB
                                          (= GenZ + 250.5 MiB 未 tie 的 lm_head)
```

自行复现 fixture 生成(需先装好 GenZ):

```bash
# 一条命令:重新生成 → 跑 parity → 同步两份 README 的数字 → 全量验证
GENZ_PYTHON=/path/to/venv/bin/python python3 tools/refresh_parity.py
```

`tools/gen_parity.py` 只负责生成;`tools/refresh_parity.py` 在它外面包了一层,
顺带把本节引用的数字同步改掉,文档就不会和 fixture 脱节。

生成器的矩阵覆盖 `bf16`、`fp8`、`int8`、`int4`、`fp32`。仓库里签入的 fixture 就
是这 28 组(bf16×21、fp8×1、int8×1、int4×4、fp32×1)—— sub-byte 档位也进了自动化用
例,和上面那条专门的 int4 金标准互为补充。重跑 `tools/refresh_parity.py` 即可重新
生成 fixture 并同步本节引用的数字。

**混合注意力、MoE 与 MLA 模型不在这组 parity 里。** GenZ 既没有线性注意力、专家算子,
也没有潜在注意力算子,Qwen3.8-27B、Qwen4-35B-A3B、GLM-5.3、GLM-5.3-Flash 与
DeepSeek-V4.1-Flash 因此没有 GenZ parity;公式由闭式单测钉住(参数量 26,893,352,960、
35,033,268,224、743,375,831,040、313,322,766,336 与 551,880,228,864 对官方 `config.json`
和 safetensors 形状,KV / 状态 / 专家流量字节等于逐算子求和,一个解码步命中的专家数,
稀疏注意力的窗口封顶,哪些层跑 DSA indexer,indexer 的键池读量,钉死的 FP4 格式下
每 token 的 KV 字节),见[建模假设](#建模假设)。

## 内置目录

**10 个 dense/GQA 模型 + 2 个混合模型**(Qwen3.8-27B、Qwen4-35B-A3B)**+ 1 个 MLA/DSA 模型**
(GLM-5.3)**+ 1 个把其中大部分结构合在一起的模型**(GLM-5.3-Flash:KDA 线性注意力 + NoPE MLA/DSA + MoE + mHC 残差)
**+ 1 个 CED / CSA2 / Engram 模型**(DeepSeek-V4.1-Flash:编码器-解码器 + 压缩稀疏注意力 + n-gram 记忆 + MoE)
—— 编辑器另支持完全自定义架构:

| 模型 | 参数量¹ | 层数 | 隐维 | 注意力 H/KV | FFN | KV² |
|---|---:|---:|---:|---:|---:|---:|
| **Meta · Llama** | | | | | | |
| Llama 3.1 8B | 8.0 B | 32 | 4096 | 32 / 8 | 14336 | 128 KiB |
| Llama 3.1 70B | 70.6 B | 80 | 8192 | 64 / 8 | 28672 | 320 KiB |
| Llama 3.1 405B | 405.8 B | 126 | 16384 | 128 / 8 | 53248 | 504 KiB |
| Llama 3.2 1B | 1.5 B | 16 | 2048 | 32 / 8 | 8192 | 32 KiB |
| Llama 3.2 3B | 3.6 B | 28 | 3072 | 24 / 8 | 8192 | 112 KiB |
| Llama 2 7B(MHA) | 6.7 B | 32 | 4096 | 32 / 32 | 11008 | 512 KiB |
| **Mistral** | | | | | | |
| Mistral 7B | 7.2 B | 32 | 4096 | 32 / 8 | 14336 | 128 KiB |
| **阿里 · Qwen 2.5** | | | | | | |
| Qwen 2.5 7B | 7.6 B | 28 | 3584 | 28 / 4 | 18944 | 56 KiB |
| Qwen 2.5 14B | 14.8 B | 48 | 5120 | 40 / 8 | 13824 | 192 KiB |
| Qwen 2.5 32B | 32.8 B | 64 | 5120 | 40 / 8 | 27648 | 256 KiB |
| **阿里 · Qwen 3.8** | | | | | | |
| Qwen 3.8 27B(混合注意力)³ | 26.9 B | 64(48 GDN + 16 全注意力) | 5120 | 24 / 4 | 17408 | 64 KiB |
| **阿里 · Qwen 4** | | | | | | |
| Qwen 4 35B-A3B(MoE)⁴ | 35.0 B | 40(30 GDN + 10 稀疏注意力) | 2048 | 16 / 2 | MoE 256 × 8 + 1 · 512 | 20.6 KiB |
| **智谱 · GLM** | | | | | | |
| GLM-5.3(MLA · DSA · MoE)⁵ | 743.4 B | 78(3 稠密 + 75 MoE) | 6144 | 64 / MLA | MoE 256 × 8 + 1 · 2048 | 93 KiB |
| GLM-5.3-Flash(KDA · MLA · DSA · MoE)⁶ | 313.3 B | 45(3 稠密 + 42 MoE) | 4096 | 64 / MLA | MoE 288 × 8 + 1 · 2048 | 16.5 KiB |
| **DeepSeek** | | | | | | |
| DeepSeek-V4.1-Flash(CED · CSA2 · MLA · MoE)⁷ | 551.9 B | 40(20 编码 + 20 解码) | 5120 | 64 / MLA | MoE 384 × 6 + 1 · 2304 | 890 B |

¹ 未共享 lm_head 口径(含 embedding + head),与 App 内显示一致。
² bf16 下每 token 的 KV cache(K + V,**只有全注意力层**、TP 分片前;dense/GQA 模型
   是全部层,Qwen3.8-27B 是 64 层里的 16 层,Qwen4-35B-A3B 是 40 层里的 10 层
   并含 indexer 键;MLA 模型 GLM-5.3 是每层一份潜在向量,另含 indexer 键;
   GLM-5.3-Flash 是每层一份潜在向量 + 一份键池缓存;DeepSeek-V4.1-Flash **钉在**
   checkpoint 的 FP4 格式上 —— 选哪档精度都是 890 B,见 ⁷)。
   (Llama-3.1-8B:128 KiB/token × 2304 token = 288 MiB,与 GenZ parity fixture
   报的每卡数值完全一致。)
³ 混合注意力(`model_type = qwen3_5`):48 层 Gated DeltaNet(16 键头 × 128、48 值头 × 128、
   卷积核 4)+ 16 层带输出门的全注意力(每 4 层一个)。GDN 层持有**固定的** fp32 状态,
   每序列 146.8 MiB(状态矩阵 144 MiB + 卷积窗口 2.8 MiB),不随上下文增长 —— 显存读数
   里是单独一段。视觉塔与 MTP 草稿头不计;无 GenZ parity。
⁴ Qwen4-35B-A3B(`model_type = qwen4_moe`):每层 FFN 都是 MoE —— 256 个路由专家
   (top-8、中间维 512)+ 1 个共享专家;10 个全注意力层是**稀疏**的(每个查询只看
   lightning indexer 选出的至多 2048 个 token);4 分支的门控残差。「3B 激活」≈ 一个
   解码步读到的权重(`active_weight_bytes`)。20.5B 的 n-gram 嵌入表放在**主机内存**
   (官方口径:不占加速器显存),单独报告;2B 的 MTP 头与视觉塔不计。
   KV/token 含 indexer 的压缩键(每层 32 个元素)。
   会改变这些数字的部署开关:SGLang 可以把 n-gram 表**留在 GPU 上**
   (`--no-ple-offload-embedding`:bf16 下多 38.1 GiB),默认还把 GDN 状态存成 bf16
   (`--mamba-ssm-dtype bfloat16`:每序列 30.7 MiB 而不是 61.4 MiB)。
⁵ GLM-5.3(`model_type = glm_moe_dsa`):每层都是 **MLA**(Q 秩 2048、KV 秩 512 + 64 RoPE,
   64 头、192 + 256 维),按权重吸收形态计 —— KV cache 每层每 token 只存一份 576 维的
   潜在向量,并在 TP 下**每卡复制**(不随 TP 缩小)。**DSA**:lightning indexer
   (32 头 × 128)给全部 token 打分、取 top-2048;78 层里只有 21 层自己跑(第 0–2 层,
   之后每 4 层一层),其余 57 层复用上一次的选择。前 3 层是稠密 FFN,后 75 层是 MoE
   (256 个路由专家 top-8 + 1 共享,中间维 2048)。「40B 激活」≈ 一个解码步读到的权重
   (`active_weight_bytes`)。归一化与约 9.95B 的 MTP 层不计;checkpoint 的 FP8 分块缩放
   因子只多 0.024%。KV/token 含那 21 层的 indexer 键(每层 128 个元素)。SGLang 在
   Blackwell 上把这个模型的 KV cache 存成 fp8、Hopper 上存成 bf16;本工具按所选模型精度计。
⁶ GLM-5.3-Flash(`model_type = glm5_next`):45 层按 3 : 1 交替 —— 3 层 **KDA**(Kimi Delta
   Attention:64 键头 × 128、64 值头 × 128、卷积核 4,门控走秩 128 的低秩投影)+
   1 层 **MLA + DSA**(第 3、7、…、43 层)。MLA 是 **NoPE**(Q 秩 1536、KV 秩 512、没有
   RoPE 部分,64 头、256 + 256 维),KV cache 每层每 token 只存一份 512 维的潜在向量。
   11 个稀疏层各自带一个键池 indexer(32 头 × 128):每个 token 缓存一份键与一份池化门
   分数(256 个元素),打分时每 4 个 token 一池,取 top-2048 个 token。KDA 层持有**固定的**
   fp32 状态,每序列 140.8 MiB(状态矩阵 136.0 MiB + 卷积窗口 4.8 MiB,bf16),
   不随上下文增长。**mHC**:4 条残差流,注意力块与 MLP 块各一个投影(`[24, 16384]`)。
   前 3 层是稠密 FFN,后 42 层是 MoE(288 个路由专家 top-8 + 1 共享,
   中间维 2048)。「18B 激活」≈ 一个解码步读到的权重(`active_weight_bytes`:16.7B)。
   官方「320B」含约 7.43B 的 MTP 草稿层,本工具不计它,也不计视觉塔(约 0.56B);
   归一化、卷积核与 FP8 分块缩放因子只多 0.007%。官方 FP8 checkpoint 里 KDA 投影、
   `kv_b_proj`、indexer 与 `lm_head` 仍是 BF16(占一个解码步读到权重的三分之一);
   本工具对全部权重按所选精度计。SGLang 在 Blackwell 与 MI355X 上把这个模型的 KV cache
   存成 fp8、在 H100 / H200 上存成 bf16;本工具按所选模型精度计。
⁷ DeepSeek-V4.1-Flash(`model_type = deepseek_v41`):**因果编码器-解码器**(CED)——
   第 0–19 层是编码器、第 20–39 层是解码器;prefill 只跑编码器,解码器层只处理提示的
   最后 128 个 token(SWA Bounded Replay;第 20 层的压缩器与 indexer 键投影仍处理整个
   提示 —— 解码器的全局 KV 由编码器末层隐状态投影而来)。每层都是**没有 `kv_b` 的 MLA**
   (Q 秩 1280、KV 秩 512,64 头、448 + 64 维;键与值是同一份 512 维潜向量,RoPE 作用在
   它的末 64 维),输出投影是分组低秩(8 组 × 秩 1024)。**CSA2**:注意力读 128 token 的
   滑动窗口 + 至多 512 条压缩条目(编码器压缩比 2、解码器 1;第 0 / 1 层只有窗口);
   压缩 KV 与 indexer 键只在 4 层(2 / 8 / 14 / 20)生成、**全部 40 层共享**;indexer
   (32 头 × 128)在 8 层运行(2 / 8 / 14 / 20,之后每 4 层一层),Reindex 层
   (24 / 28 / 32 / 36)只在 16,384 个候选位置里打分。KV cache 因此每 token 只有 1,600 个
   元素,并**钉在 checkpoint 的 FP4 格式**上(主 KV 每 16 个元素 1 B 缩放、indexer 键
   MXFP4):每 token 890 B,与论文一致,不随所选精度变。路由专家(384 个 top-6、中间维
   2304,+ 1 共享)同样钉在 **MXFP4**(每元素 17/32 B);其余权重按所选精度计。
   「16B 激活」≈ 一个解码步读到的权重(`active_weight_bytes`),「8B」是只跑编码器的
   prefill。**Engram**(第 1 / 14 层):196.6B 条目的 FP8 哈希表(含缩放 188.8 GiB)在
   **主机内存**;每个 token 每层查 6144 个条目,再过每卡复制的 `[25600, 6144]` 投影。
   mHC:4 条残差流(`hc_fn [24, 20480]`,checkpoint 里是 F32,按所选精度计)。压缩器的
   池化矩阵乘、top-k 排序、归一化与 indexer 的 ReLU / softmax 不计(< 权重的 0.001%);
   DSpark 投机解码、DP attention 与视觉塔不建模。FP4 专家的矩阵乘在 Blackwell / MI355X
   上是原生的,Hopper 上要先反量化成 FP8(H100 / H200 上的专家 GEMM 实际慢一倍),
   本工具在所有芯片上都按 fp4 峰值计。

**17 款加速器**:

| 芯片 | 峰值 BF16/FP16 | 显存 | HBM 带宽 | 片间互联 |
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
| **华为** | | | | |
| 昇腾 910B | 320 TF | 64 GiB | 600 GiB/s | HCCS 392 GiB/s |
| 昇腾 910C | 800 TF | 128 GiB | 3200 GiB/s | HCCS 784 GiB/s |
| 昇腾 950PR | 500 TF | 128 GiB · HiBL | 1600 GiB/s | UB 2000 GiB/s |
| 昇腾 950DT | 500 TF | 144 GiB · HiZQ | 4000 GiB/s | UB 2000 GiB/s |

容量与带宽用的是**二进制**单位(GiB)—— 这正是模型内部实际用的口径(GenZ 自身的
带宽/容量前缀也是二进制,只有 FLOPS 用 SI)。表里的数字与内置表逐值一致。

³ 链路延迟 0.25 µs。昇腾规格为多源核对的公开口径(华为路线图 / HC'25 发布 /
芯片数据库);子版本间存在差异,精确选型请配合「自定义系统」。

## 精度档位

七档精度,乘数与 GenZ 完全一致。计算乘数决定可达 FLOP/s,内存乘数决定每元素字节数:

| 精度 | 计算乘数 | 每元素字节 | 说明 |
|---|---:|---:|---|
| `fp32` | 2 | 4 B | |
| `bf16` | 1 | 2 B | 默认 |
| `fp8` | 0.5 | 1 B | |
| `int8` | 0.5 | 1 B | |
| `int4` | 0.25 | 0.5 B | sub-byte —— 每元素半字节 |
| `fp4` | 0.25 | 0.5 B | sub-byte |
| `int2` | 0.125 | 0.25 B | sub-byte —— 每元素四分之一字节 |

sub-byte 档位正是内存口径要用**精确有理数**(分子 / 分母)而不是浮点转整数的原因:
把 `0.5` 截断成整数会让整套内存模型静默归零。

所选精度作用于全部权重与缓存 —— 除了模型把某个张量角色**钉在** checkpoint 格式上的
情形(QAT 训练出来的格式):DeepSeek-V4.1-Flash 的路由专家是 MXFP4(每元素 17/32 B:
4-bit 元素 + 每 32 个元素 1 B 缩放),KV cache 是 FP4 + 每 16 个元素 1 B 缩放
(每元素 9/16 B)。不论选哪档精度,这两处都按 checkpoint 格式计、其余按所选精度,
摘要里的「格式」一行会点名。

## 预设场景

十八种一键配置,都是真实会部署的形态:

| 预设 | 配置 |
|---|---|
| 8B 单卡 | Llama-3.1-8B · 1×H100 · bf16 · 2K 上下文 |
| 70B 8卡 | Llama-3.1-70B · 8×H100(TP 8)· bf16 · 2K 上下文 |
| 70B 昇腾 | Llama-3.1-70B · 8×Ascend 910C(TP 8)· bf16 · 2K 上下文 |
| Qwen 32B | Qwen2.5-32B · 4×H100(TP 4)· bf16 · 2K 上下文 |
| Qwen3.8 27B | Qwen3.8-27B(混合 GDN + 全注意力)· 1×H100 · bf16 · 2K 上下文 |
| Qwen3.8 32K | Qwen3.8-27B · 1×H100 · bf16 · 32K 输入 + 1K 输出 |
| Qwen4 35B | Qwen4-35B-A3B(MoE 256×8 + 1 共享 · 稀疏注意力 · GDN)· 1×H100 · bf16 · 2K 上下文 |
| Qwen4 35B 32K | Qwen4-35B-A3B · 1×H100 · bf16 · 32K 输入 + 1K 输出 |
| GLM-5.3 8卡 | GLM-5.3(MLA + DSA 稀疏注意力 · MoE 256×8 + 1 共享)· 8×GH200(TP 8)· **fp8** · 8K 输入 + 1K 输出 |
| GLM-5.3 32K | GLM-5.3 · 8×GH200(TP 8)· fp8 · 32K 输入 + 1K 输出 |
| GLM-Flash 8卡 | GLM-5.3-Flash(KDA + MLA/DSA 混合注意力 · MoE 288×8 + 1 共享)· 8×H100(TP 8)· **fp8** · 8K 输入 + 1K 输出 |
| GLM-Flash 32K | GLM-5.3-Flash · 8×H100(TP 8)· fp8 · 32K 输入 + 1K 输出 |
| DS-V4.1 8卡 | DeepSeek-V4.1-Flash(CED 编码器-解码器 · CSA2 压缩稀疏注意力 + 滑动窗口 · Engram · MoE 384×6 + 1 共享)· 8×H100(TP 8)· **fp8** · 8K 输入 + 1K 输出 |
| DS-V4.1 32K | DeepSeek-V4.1-Flash · 8×H100(TP 8)· fp8 · 32K 输入 + 1K 输出(prefill 只跑编码器;KV 每 token 仅 890 B) |
| 405B 8卡 | Llama-3.1-405B · 8×B100(TP 8)· bf16 · 2K 上下文 |
| int4 量化 | Llama-3.1-8B · 8×H100 · **int4** · 2K 上下文 |
| 长上下文 32K | Llama-3.1-8B · 1×H100 · 32K 输入 + 1K 输出 |
| 高并发 b=64 | Llama-3.1-8B · 1×H100 · batch 64 · 2K 上下文 |

## 建模假设

工具给出的每个数字都建立在少量假设之上。这些假设继承自 GenZ(以保证结果可比),
但值得摊开讲清楚:

| 假设 | 取值 | 出处 |
|---|---|---|
| 片上带宽 | 18000 GiB/s,**所有芯片同值** | GenZ `NPU.__init__(onchip_mem_bw=18000)` 的全局默认,`get_inference_system` 从不按芯片覆盖 |
| 计算 / 访存 / 通信效率 | 1.0(不折减) | GenZ 的 `system_eff=1`;可在「自定义系统」里调低 |
| 集合通信 | 环形 AllReduce / AllGather,启动开销 5 µs | GenZ `collective_times.py` |
| 权重 / KV 容量口径 | **TP 分片后每卡** | 与 GenZ 自身的显存检查同口径 |
| `lm_head` 口径 | Rust 计入未 tie 的 V×D head 权重 | GenZ summary_table 按 tied 口径不含它,parity 测试已补偿差值 |
| Decode KV 窗口 | `input + output` token | 稠密注意力读取完整上下文。稀疏注意力的前后缀共享一次 top-k 预算，按两段候选数分摊。CSA2 另计最近的滑动窗口。 |
| 混合注意力 | Qwen3.8-27B:KV 只算 16 个全注意力层;GDN 状态 fp32、每序列 146.8 MiB、不随上下文变;TP 按 value 头分片 | 官方 `config.json`(`layer_types`、`full_attention_interval`、`attn_output_gate`、`mamba_ssm_dtype: float32`)与 safetensors 里的 `in_proj_qkv / in_proj_z / in_proj_a / in_proj_b` |
| GDN prefill 分块 | C = 64;状态每块读 + 写一次;块内中间矩阵视为片上,不计片外流量 | FLA / vLLM 内核的常用分块 |
| GDN 计算量 | decode 每头每 token `3·Dk + 2·Dv + 3·Dk·Dv`;prefill 每 token `c·(3·Dk + 2·Dv) + 3·Dk·Dv + c²/6`,`c = min(S, C)`;按**模型精度的峰值算力**计 —— 实际内核的状态运算是 fp32,这一项的耗时是下界(约占 prefill 的 5%) | 分块 gated delta 规则(WY 表示)的矩阵乘计数 |
| GDN decode 状态流量 | 每步从 HBM 读 + 写状态:每层每序列 `2 × Hv·Dk·Dv × 4 B`,随 batch 线性增长 | vLLM `fused_recurrent_gated_delta_rule` 内核 |
| MoE 路由 | 全部专家常驻,每个 token 只过 top-k 个;一个解码步读「被任一 token 命中」的专家:均匀路由下 `E × (1 − (1 − k/E)^batch)`(batch 1 命中 8 个、batch 32 命中 163 个、prefill 全部);真实路由更倾斜、命中更少,所以这是上界。TP 分片专家中间维;路由、indexer 投影与 PLE 投影在每卡**复制** | Qwen4 的 `experts.gate_up_proj [256, 1024, 2048]` / `down_proj [256, 2048, 512]`、`mlp.gate [256, 2048]`、`shared_expert_gate [1, 2048]`;GLM-5.3 的 `experts.{gate,up,down}_proj [2048, 6144]` / `[6144, 2048]`、`mlp.gate [256, 6144]`(没有共享专家门那一列) |
| 稀疏注意力(QSA) | 每个查询只看至多 2048 个 token(512 块);KV 缓存仍存整个上下文,只是读被封顶。indexer 对全部压缩块打分(4 个 token 压成 1 个 128 维的键),其键缓存计入 KV/token | Qwen4 config `indexer_budget 2048`、`indexer_compress_ratio 4`、`indexer_head_dim 128`;`index_qk_proj [640, 2048]` |
| MLA(GLM-5.3) | 两个相位都按权重吸收形态计:`QKV down`(Q 秩 2048 + KV 秩 512 + 64 RoPE,从隐状态出发的一个 GEMM)、`Q up`(16384 × 2048)、`KV up`(28672 × 512 —— 既把 q 吸收到潜在空间,又把聚合后的潜在向量投回值维,MACs 恰为每查询 m × k)、`Logit` 在 576 维潜在向量上打分、`Attend` 在 512 维潜在向量上聚合并**复用 `Logit` 刚读入的数据**(不出第二次片外,KV 里不重复计)。KV/token = 576 × 层数。TP 下只有 `Q up` / `KV up` / `OutProj` 按头分片;降维投影、indexer 与 **KV cache 在每卡复制** | GLM-5.3 `config.json`(`q_lora_rank 2048`、`kv_lora_rank 512`、`qk_nope_head_dim 192`、`qk_rope_head_dim 64`、`v_head_dim 256`),safetensors `q_a_proj [2048, 6144]` / `q_b_proj [16384, 2048]` / `kv_a_proj_with_mqa [576, 6144]` / `kv_b_proj [28672, 512]`;SGLang 的 DSA 内核(`flashmla_sparse` prefill、`flashmla_kv` decode)直接吃压缩 KV |
| DSA indexer 与稠密首层(GLM-5.3) | 每个查询的 top-k 预算 2048 token;indexer(32 头 × 128,不压缩)只在自带它的 21 层运行(`index_topk_freq 4`、`index_skip_topk_offset 3`),其余 57 层复用上一次的选择;top-k 排序本身不建模,prefill 的 KV 读与其他模型一样按每层一遍计。前 3 层是稠密 FFN(`first_k_dense_replace 3`),后 75 层是 MoE 块。MTP 投机解码与 DP attention 不建模 | GLM-5.3 `config.json`(`index_topk`、`indexer_types = FFFsssFsss…`、`first_k_dense_replace`、`mlp_layer_types`),transformers `glm_moe_dsa` |
| 门控残差与 n-gram 表 | 超连接混合器 = 各两个 GEMM(秩 256 × 宽度 8192),类别 *Residual*;`block_inject` / 归一化与 PLE 的卷积不计(< 权重的 0.02%)。20.5B 的 n-gram 表是主机内存里的查表:无 MACs、不占加速器显存,以 `host_weight_bytes` 单独报告 | `*_hyper_connection.input_mix_{down,up}`、`ple.key_proj [8192, 2048]`;模型卡「35B 总 / 3B 激活,另加 20B n-gram 嵌入」 |
| KDA(GLM-5.3-Flash) | 34 个线性注意力层沿用 GDN 的分块 delta 规则内核模型(状态大小、状态读写与分块矩阵乘相同 —— 逐通道门控只多出逐元素运算):`GDN in`(24,896 × 4096:q、k、v + β + 两个秩 128 的门控降维投影)、`GDN gate`(16,384 × 128:门控升维 `f_b` / `g_b`)、`GDN core`、`GDN out`。状态 fp32、每序列 140.8 MiB、不随上下文变;卷积核与归一化不计。MTP 投机解码、EP 与 DP attention 不建模;官方 1M 上下文在 UI 滑块(32K)与 analyzer 上限(256K)之外 | GLM-5.3-Flash `config.json`(`layer_types = LLLS…`、`linear_attn_config`:64 头 × 128、`short_conv_kernel_size 4`),safetensors `q/k/v_proj [8192, 4096]`、`f_a_proj` / `g_a_proj [128, 4096]`、`f_b_proj` / `g_b_proj [8192, 128]`、`b_proj [64, 4096]`;transformers `glm5_next` |
| NoPE MLA 与键池 indexer(GLM-5.3-Flash) | 11 个全注意力层是没有 RoPE 部分的 MLA:`QKV down`(1536 + 512)、`Q up`(16384 × 1536)、`KV up`(32768 × 512),`Logit` 与 `Attend` 都在 512 维潜在向量上(后者在片上复用,不重复计)。每层自带 indexer(32 头 × 128):每个 token 缓存一份键与一份池化门分数(256 个元素,计入 KV/token),打分读全部 ⌈ctx/4⌉ 个池(每池 4 × 256 个元素),MACs 按压缩键计;池化的矩阵乘、top-k 排序与强制入选的尾池不建模;prefill 的 indexer 读按整个窗口每层一遍计 | GLM-5.3-Flash `config.json`(`q_lora_rank 1536`、`kv_lora_rank 512`、`qk_rope_head_dim 0`、`mla_use_nope`、`index_topk 2048`、`index_kpool 4`),safetensors `kv_a_proj_with_mqa [512, 4096]`、`indexer.wk` / `index_kpool_compress_gate [128, 4096]`;transformers `glm5_next` |
| mHC(GLM-5.3-Flash) | 流形约束超连接:4 条残差流,注意力块与 MLP 块各一个 GEMM(`HC attn` / `HC ffn`,24 × 16384,类别 *Residual*,TP 下**每卡复制**);残差流的逐元素混合与 Sinkhorn 迭代不建模;模型级的汇合是直接取平均(没有权重) | safetensors `hc_{attn,ffn}_fn [24, 16384]`;transformers `DeepseekV4HyperConnection`;`config.json`(`mhc`、`hc_mult 4`、`hc_sinkhorn_iters 20`) |
| CED(DeepSeek-V4.1-Flash) | 因果编码器-解码器:第 0–19 层是编码器、第 20–39 层是解码器。prefill 只对整个提示跑编码器;解码器层只处理提示的最后 128 个 token(SWA Bounded Replay),但第 20 层的压缩器与 indexer 键投影仍处理整个提示(解码器的全局 KV 由编码器末层隐状态投影而来)。decode 跑全部 40 层 | DeepSeek-V4.1 技术报告(CED、Bounded Replay);`config.json`(`compress_ratios`、`kv_source_layer_ids`、`sliding_window 128`);SGLang `--enable-decoder-swa-bounded-replay`、vLLM `decoder_replay` |
| 没有 `kv_b` 的 MLA 与分组输出投影(DeepSeek-V4.1-Flash) | 每层:`QKV down`(Q 秩 1280 + KV 秩 512,没有追加的 RoPE 键 —— RoPE 作用在潜向量的末 64 维)、`Q up`(32,768 × 1280)、没有 `KV up`(键与值是同一份 512 维潜向量)、`Logit` 与 `Attend` 都在 512 维潜向量上(后者在片上复用),然后是分组低秩输出投影:`OutProj a` 拆成 8 个 GEMM(各 1024 × 4096,每组 8 头 —— 块对角的 `wo_a [8192, 4096]` 按单个 GEMM 计会把 MACs 多算 8 倍)、`OutProj b`(5120 × 8192,行并行) | `config.json`(`q_lora_rank 1280`、`kv_lora_rank 512`、`qk_rope_head_dim 64`、`o_lora_rank 1024`、`o_groups 8`);safetensors `wq_a [1280, 5120]`、`wq_b [32768, 1280]`、`wkv [512, 5120]`、`wo_a [8192, 4096]`、`wo_b [5120, 8192]`;没有 `kv_b_proj` |
| CSA2 + 分层 indexer + 滑动窗口(DeepSeek-V4.1-Flash) | 每层注意力读 128 token 的滑动窗口(官方内核里是 FP8 环形缓存,这里按每序列固定的**状态**计、用 KV 格式换算)+ 至多 512 条压缩条目(编码器压缩比 2、解码器 1;第 0 / 1 层只有窗口)。压缩 KV 与 indexer 键(32 头 × 128,来自 512 维潜向量)只在 4 层(2 / 8 / 14 / 20)生成、**全部 40 层共享**;indexer 在 8 层运行(2 / 8 / 14 / 20,之后每 4 层一层)—— Full 层对全部压缩位置打分,Reindex 层(24–36)只在第 20 层选出的 16,384 个候选位置(2048 块 × 8)里打分;其余 30 层(Reuse)读共享的压缩 KV、沿用这个选择,第 0 / 1 层只有窗口。KV cache 因此每 token 1,600 个元素。不建模:压缩器的门控池化矩阵乘、候选块选择、top-k 排序,以及因果掩码让 prefill indexer 实际只做一半功 | `config.json`(`compress_ratios = [0, 0, 2 × 18, 1 × 20]`、`kv_source_layer_ids [2, 8, 14, 20]`、`index_source_layer_ids [2, 8, 14, 20, 24, 28, 32, 36]`、`index_topk 512`、`candidate_topk_blocks 2048`、`candidate_block_size 8`、`sliding_window 128`);safetensors 压缩器 `wkv` / `wgate [512, 5120]`、indexer `wk [128, 512]`、`wq_b [4096, 1280]`、`weights_proj [32, 5120]`;SGLang `dsv41_sparse.py` |
| 钉死的 checkpoint 格式(DeepSeek-V4.1-Flash) | 路由专家是 MXFP4(每元素 17/32 B)、KV cache 是 FP4 + 每 16 个元素 1 B 缩放(每元素 9/16 B;每 token 890 B,与论文一致),**不随所选精度变**;其余权重按所选精度计。专家的 MACs 按 fp4 峰值计(0.25× bf16)—— Blackwell / MI355X 上是原生矩阵乘,Hopper 上要先反量化成 FP8,H100 / H200 上的专家 GEMM 实际比模型慢约一倍 | `config.json`(`expert_dtype fp4`);safetensors `experts.*.w1` / `w3 [2304, 2560]`(FP4 打包的 int8)+ `scale [2304, 160]`(E8M0)、`w2 [5120, 1152]` + `scale [5120, 72]`;技术报告的 FP4 KV cache |
| Engram(DeepSeek-V4.1-Flash) | 196.6B 条目的 FP8 哈希表(含缩放字节 188.8 GiB)在**主机内存** —— `host_weight_bytes`,不占加速器显存(同 Qwen4 的 n-gram 表);每个 token 在每个 Engram 层(1 / 14)查 3 阶 × 8 个哈希头 × 256 = 6144 个条目,再过每卡**复制**的 `[25600, 6144]` 投影(每条残差流一份键 + 一份共享的值),因为表的行是分片的,之后一次 AllReduce(每 token 6144 个元素)。查表没有 MACs;主机 ↔ 设备的传输、哈希与门控不计 | `config.json`(`engram_layer_ids [1, 14]`、8 个哈希头、n-gram 阶 2 / 3 / 4);safetensors `engram.embed.weight [384M, 256]`(FP8)+ `embed.scale`(E8M0)、`wkv [25600, 6144]`;vLLM `cpu_offload` 与 SGLang 的主机表部署方案;技术报告的 RDMA 预取 |

其中 `onchip_bw = 18000` 最值得留意:它实质影响 decode 阶段的屋顶线(decode 把激活与
输出放片上),而绝大多数加速器并没有公开的对应数字。Roofline **图**的横轴绕开了它
(强度只计片外流量),但延迟数值仍然依赖这个假设。

## 快速开始

```bash
# 最快速验证:建模核心测试(纯 Rust,不需要 wasm 工具链)
cargo test --workspace

# 本地跑 Web UI
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
cd crates/web && trunk serve      # → http://localhost:8080

# 发布构建 → crates/web/dist/(纯静态文件,随处部署)
cd crates/web && trunk build --release

# 部署在子路径下(例如 Pages 的 https://<user>.github.io/Analyzer/)时,基路径必须一致,
# 否则页面会去域名根路径找 WASM 与脚本,整页空白:
cd crates/web && trunk build --release --public-url /Analyzer/
```

`crates/web/Trunk.toml` 里显式钉了 `public_url = "/"`(根路径部署);子路径部署按上面
在命令行覆盖,不要改这个文件。产物是纯静态文件,任何静态托管都能用;WASM 需以
`Content-Type: application/wasm` 下发(多数托管与 `trunk serve` 都已如此,否则浏览器会
退回较慢的 `instantiate` 路径并在控制台警告)。

`Trunk.toml` 指定用根 `Cargo.toml` 里的 `web-release` profile(`opt-level = "z"` + LTO、不开 overflow checks)构建;
默认的 `release` profile 归 `genz` 命令行版。release 构建的 WASM 是 **≈500 KB**,JS 约 35 KB;整个 `dist/`(含字体与 vendored 的
ECharts)约 1.5 MB。debug 构建大约是它的 25 倍 —— 部署时务必带 `--release`。

CI 在每次推送到 `main` 与每个 PR 上跑 `cargo fmt --check`、
`cargo clippy --workspace --all-targets -- -D warnings`、`cargo test`、WASM 构建与 release Trunk 构建 ——
外加一道体积闸门:release WASM 超过 1 MB 即失败。

## 诚实的局限

本工具是**解析式近似估算**,不是模拟器:不含调度、kernel 融合、CUDA graph、
真实 attention kernel 的非线性等效应。目标误差 ±5–10%——适合架构探索与量级判断,
不适合精确性能承诺。

具体来说,Web 应用目前不建模:专家 / 流水线并行、DP attention、chunked prefill、投机解码
(含 MTP)、continuous batching,以及 KV cache 的分级卸载 —— 前五项仓库里的 `genz` 命令行版都能算
(见[一个仓库里的两套分析器](#一个仓库里的两套分析器))。

## FAQ

**我的数据会外传吗?** 不会。整个模型以 WASM 形式在浏览器里跑,没有服务端、
没有埋点,页面加载完之后不再发任何网络请求。

**为什么 int4 的显存是 bf16 的四分之一?** 因为每元素字节数从 2 B 变成 0.5 B,
正好差四倍。量化不改变参数量,只改变每个参数占多少字节。

**TP 是什么,怎么选?** 张量并行把每个矩阵切到多卡上。选「能让模型装得下的最大
TP」:70B 在 H100 上 TP 8 时,权重从约 141 GB(约 131 GiB)降到每卡约 16 GiB。

**为什么算出来的延迟比我实测的低?** 这个模型没有调度器、没有 kernel 级融合、
也没有排队延迟。它是屋顶线:一个把效率因子调低之后的乐观上界。

**表里没有的模型/芯片能用吗?** 能 —— 左栏的编辑器接受任意架构与任意硬件规格,
包括自定义片上带宽与效率因子。

**为什么用 Rust 而不是 Python?** 建模核心是一个零依赖的纯函数,因而可以在 host
上直接测试、能编到 WASM、也快到可以在每次改动时重算整个模型。

## Roadmap

- [x] MoE 算子(仅张量并行)
- [ ] 专家并行
- [ ] 流水线并行与策略自动搜索
- [ ] Chunked prefill / 投机解码建模
- [ ] Pareto 前沿(延迟 vs 吞吐,扫 batch/TP)

## 贡献指南

欢迎 issue 与 PR。真正要紧的是建模核心:改动公式时请保持 GenZ parity fixture 全绿,
并为这次改动补一条能覆盖它的用例 —— 那套金标准是「看起来合理的数字」与「正确的
数字」之间唯一的防线。

```bash
cargo test --workspace                  # GenZ parity + analyzer 单测 + web 的图表/格式化测试
cargo clippy --workspace --all-targets -- -D warnings
```

## 许可与致谢

[MIT](LICENSE)。建模公式、效率系数与精度乘数表移植自
[GenZ-LLM-Analyzer](https://github.com/astra-sim/GenZ-LLM-Analyzer)(MIT,
ICCAD'26 论文工具,现名 ECHELON)。`crates/analyzer` 是它的移植(衍生作品),上游的
版权声明与 MIT 许可原文逐字保留在 [`LICENSE-GenZ`](LICENSE-GenZ);`index.html` 把它
拷进每次构建产物,文件缺失时会有测试失败。`crates/web/assets/js/echarts.min.js` 是 npm 包
[ECharts 5.6.0](https://echarts.apache.org/) 里 `dist/echarts.min.js` 的逐字节相同副本
(Apache-2.0,© The Apache Software Foundation)。许可原文镜像自同一个 npm 包、保持包内
的目录布局,放在 `crates/web/assets/js/echarts-license/`(`LICENSE`、`NOTICE`,以及内嵌
d3 代码的 BSD-3 许可 `licenses/LICENSE-d3`);`index.html` 整目录拷贝 `assets/js`,
所以它们随每次构建一起发布。bundle 里的版本串与这一节不一致时,会有测试失败。

随包分发的网页字体 —— [IBM Plex Sans](https://github.com/IBM/plex) 与
[IBM Plex Mono](https://github.com/IBM/plex)(Copyright © 2017 IBM Corp.,保留字体名
"Plex")、[Chakra Petch](https://github.com/m4rc1e/Chakra-Petch)(Copyright 2018 The
Chakra Petch Project Authors)—— 是 [Fontsource](https://fontsource.org/) 发布的 latin
子集的未修改副本,按 SIL Open Font License 1.1 分发。许可原文随字体文件放在
`crates/web/assets/fonts/`(`OFL-IBM-Plex.txt`、`OFL-Chakra-Petch.txt`);新增字体家族
却不带许可文件时,会有测试失败。
