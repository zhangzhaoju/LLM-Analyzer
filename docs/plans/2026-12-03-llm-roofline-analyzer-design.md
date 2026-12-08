# LLM Roofline Analyzer — 设计文档

日期:2026-12-03
状态:已与用户逐节确认

## 1. 背景与目标

参考 [GenZ-LLM-Analyzer](https://github.com/astra-sim/GenZ-LLM-Analyzer)(Georgia Tech,ICCAD'26 论文工具,原名 GenZ / 现名 ECHELON),用 **纯 Rust** 实现一个网页版 LLM 推理性能分析器:给定模型架构、硬件规格、并行策略与 serving 参数,解析估算 **TTFT / TPOT / 吞吐 / 显存占用**,并给出 roofline 可视化与逐算子分解。

**已确认的关键决策**:

| 决策点 | 选择 |
|---|---|
| 应用形态 | 纯 Rust WASM 单页应用,静态部署(GitHub Pages),无后端 |
| MVP 范围 | 最小闭环:Dense + GQA 模型、TP 并行、常见 GPU、bf16/fp8/int4 |
| 前端框架 | Leptos(细粒度 Signal,无虚拟 DOM) |
| 精度定位 | 移植 GenZ 建模公式与效率系数,目标误差 ±5-10%,与 GenZ 已知结果交叉验证 |

**明确不做(YAGNI)**:后端、数据库、用户系统、MoE/PP/chunked prefill/投机解码、HF 在线拉取——均留待 MVP 验证后迭代。接口按 GenZ 概念设计(`ModelConfig`/`NPU`/`Parallelism`),后续扩展不改骨架。

## 2. 整体架构与数据流

```
┌─────────────────────── 浏览器(纯静态部署) ───────────────────────┐
│  ┌── UI 层 (Leptos, Signal) ────────┐   ┌── 建模核心 (纯 Rust) ─┐│
│  │ 参数面板                          │   │ model.rs   算子生成   ││
│  │  ├ 模型选择/编辑 ──ModelConfig──► │ ─►│ npu.rs     roofline  ││
│  │  ├ 硬件选择/编辑 ──NpuSpec──────►  │ ─►│ comm.rs    AllReduce ││
│  │  └ TP/batch/精度/上下文长度       │   │ analyze.rs 汇总输出   ││
│  │ 结果区:指标卡/roofline图/分解表    │   └────────▲─────────────┘│
│  └───────────────────────────────────┘            │              │
│                    ECharts(wasm-bindgen 嵌入,~30 行 JS 胶水)      │
└───────────────────────────────────────────────────────────────────┘
```

- 所有输入是 Leptos Signal;输出用 `Memo` 派生缓存,参数一变即增量刷新,无按钮/请求/loading 态。
- 建模核心是**零依赖纯函数库**:`fn analyze(config) -> Result<Report, AnalysisError>`,不依赖 wasm/leptos,可主机端 `cargo test`。
- 模型与硬件参数**内置为 Rust 常量表**(约 15 个常见模型、10+ 硬件),离线可用。

## 3. 建模核心(移植 GenZ 公式)

### 输入结构

```rust
ModelConfig { layers, hidden, heads, kv_heads, vocab, intermediate, ... }  // GQA 天然支持
NpuSpec     { flops, mem_bw, mem_size, icn_bw, icn_latency, eff_c, eff_mem, eff_comm }
Analysis    { batch, input_tokens, output_tokens, tp, bits }
```

### 计算流程

1. **算子生成**(`model.rs`):一层 Transformer 展开为算子列表——QKV 投影、O 投影、MLP gate/up/down、attention(KV 读写)、LM head。每个算子标注 FLOPs 与读写字节数(权重按精度位数计)。prefill 为 GEMM(计算主导)、decode 为 GEMV(访存主导),两套形状。
2. **逐算子计时代价**(`npu.rs`):屋顶线 + GenZ 精度乘数表
   (`compute_multiplier: bf16=1, fp8=0.5, int4=0.25, …`;
   `mem_multiplier: bf16=2B, fp8=1B, int4=0.5B, …`):
   `T_op = max(C_op / (FLOPS × Eff_C), M_op / (BW × Eff_mem))`
3. **TP 通信**(`comm.rs`):环形 AllReduce 解析式(每层 2 次):
   `t = 5µs + 2(N−1)·latency + 2(N−1)·(M/N)/icn_bw`
   TP 下权重/注意力头分片。

### 输出

```rust
Report {
  ttft_ms, tpot_ms, tokens_per_s,
  weight_gb, kv_gb, total_gb, fits_in_memory,
  per_op: Vec<OpStat { name, flops, bytes, ms, bound_by }>,
}
```

### 验证策略

从 GenZ 仓库 notebook 提取约 20 组已知输入→输出对,固化为 `tests/` 数据文件,Rust 实现必须匹配(±1% 数值容差);同时作为后续扩展(MoE 等)的回归保障。

## 4. UI 设计(Leptos)

### 布局(单页、桌面优先,宽屏三区)

```
┌─ LLM Roofline Analyzer ────────────────────────────────────────┐
│ [模型▾] [硬件▾] [精度▾] [TP▾]          ← 顶栏全局选择            │
├──────────────┬─────────────────────────────────────────────────┤
│ 参数面板      │ TTFT / TPOT / 吞吐 / 显存      ← 4 张指标卡       │
│ · batch      │ ┌ Roofline 图 ────────┐ ┌ 逐算子耗时堆叠图 ┐     │
│ · in_len     │ │ log(FLOPs/Byte) vs  │ │ GEMM/attention/  │     │
│ · out_len    │ │ Attainable,算子散点  │ │ 通信分色         │     │
│ ▸ 模型详情    │ └─────────────────────┘ └──────────────────┘     │
│ ▸ 硬件详情    │ ▸ 逐算子明细表:名称/FLOPs/字节/耗时/受限于       │
│              │ ▸ 显存构成:权重 vs KV 随 out_len 增长曲线         │
└──────────────┴─────────────────────────────────────────────────┘
```

### 交互细节

- 参数即 Signal → `Memo` 派生重算 → 指标与图表即时刷新(微秒级计算)。
- 显存超限:指标卡标红 "OOM: 需要 xx GB / 可用 yy GB"。
- 模型/硬件下拉各带 "自定义…" 项,展开表单改本地副本,不污染内置表。

### 图表方案

嵌入 ECharts:`wasm-bindgen` + 薄 JS 胶水(~30 行);Leptos 组件 `EChart` 持实例,`Effect` 中 `setOption` 增量更新。纯 Rust 图表库(gnuplot-rs / charts-rs)不适合交互场景,故选此折中;这是唯一非 Rust 部分。

## 5. 项目结构

```
roofline/
├── Cargo.toml              # workspace
├── crates/
│   ├── analyzer/           # 建模核心(纯 Rust,零 wasm 依赖)
│   │   ├── src/{model,npu,comm,analyze,units}.rs
│   │   ├── src/data/{models.rs,systems.rs}
│   │   └── tests/parity.rs # GenZ 交叉验证(±1%)
│   └── web/                # Leptos UI(wasm32)
│       ├── src/{app,panels,charts,components}/
│       └── assets/echarts.js + glue.js
└── docs/plans/
```

## 6. 错误处理

- 建模核心不 panic:非法输入(`kv_heads > heads`、TP 不整除 heads、显存超限)返回 `Result<Report, AnalysisError>`;UI 就地显示在对应控件旁。
- 数值边界(0 层、超长上下文)钳位并给警告。
- 单位换算统一走 `units.rs`(GB/GiB、TFLOPS/OPS),集中一处杜绝换算错误。

## 7. 测试与构建

1. **单元测试**:每个公式的手算样例。
2. **parity 测试**:GenZ notebook ~20 组已知结果做金标准(±1%)。
3. **WASM 冒烟**:`wasm-bindgen-test` 跑 `analyze()` 全流程。

构建 `trunk`(备选 `cargo-leptos`);CI(GitHub Actions)跑 ①②;发布 GitHub Pages 静态站。

## 8. 迭代路线(MVP 之后)

MoE 算子与 EP → PP 与并行策略自动搜索 → chunked prefill / 投机解码 → Pareto 前沿可视化 → HF config 在线拉取。

## 实现增补(2026-12-04)

原设计之后的实现偏差记录(均为实现优于或等价于原设计的部分):

- **模块划分**:算子代数与计时代价落在 `ops.rs`(Op 类型与算术)与
  `roofline.rs`(屋顶线计时),而非原设计的单一大模块;数据表在
  `model.rs` / `npu.rs`(模型与硬件内置表)。
- **错误展示**:UI 顶部横幅(替代原设计的「就地显示在对应控件旁」),
  对 OOM 等全局性错误更直观,实现也更简单。
- **JS 胶水约 150 行**(而非设计稿估计的 ~30 行):ECharts option 主体在
  Rust 侧序列化为 JSON 传入,但 tooltip / 坐标轴 formatter 必须是驻留
  JS 侧的函数回调,无法跨 wasm 边界序列化,故胶水行数高于估计;
  除 vendored ECharts 外全部逻辑仍在 Rust。
- **WASM 冒烟**:未引入 `wasm-bindgen-test`,由主机侧测试
  (`cargo test --workspace`)覆盖 `analyze()` 全流程与渲染 option 的
  构建,等价且免 wasm 工具链依赖。
