# LLM Roofline Analyzer 实施计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 纯 Rust 实现 GenZ-LLM-Analyzer 风格的 LLM 推理性能分析器:Leptos WASM 单页应用 + 零依赖建模核心库。

**Architecture:** Cargo workspace 两 crate:`analyzer`(纯函数建模库,移植 GenZ 公式,主机端可测)与 `web`(Leptos CSR + ECharts 嵌入)。UI 全部参数为 Signal,`Memo` 派生重算。

**Tech Stack:** Rust stable(wasm32-unknown-unknown)、Leptos 0.8 CSR、trunk、wasm-bindgen、ECharts 5(vendored)。

**设计文档:** `docs/plans/2026-12-03-llm-roofline-analyzer-design.md`(已确认)

---

## 移植自 GenZ 的关键事实(实现时唯一权威参考)

以下是从 GenZ 源码逐行核对过的公式/口径。**不要凭记忆改**,有疑问查 GenZ 源(文件路径已注明):

1. **单位制**(`GenZ/unit.py`):计算用 SI(FLOPS: T=1e12);**带宽/容量用二进制前缀**(BW: GB/s=2^30 B/s;内存 GB→×1024 MB→×2^20 B)。`Flops` 字段是 bf16 峰值 FLOP/s;`op_rate = Flops/2`(MAC/s,1 MAC=1 乘+1 加)。
2. **精度乘数**(`GenZ/npu.py` 顶部):compute_multiplier{fp32:2, bf16:1, fp8:0.5, int8:0.5, int4:0.25, fp4:0.25, int2:0.125};mem_multiplier{fp32:4, bf16:2, fp8:1, int8:1, int4:0.5, fp4:0.5, int2:0.25}(字节/元素)。
   - **字节数必须用有理数,不能浮点转整数**:sub-byte 档位(int4/fp4=0.5 B,int2=0.25 B)每元素不足 1 字节,`mem_multiplier(bits) as u64` 会截断成 **0** ⇒ 整张算子表访存量归零、显存报告与「访存受限」判定全部失真(decode TPOT 会塌缩到 0.0041 ms 这种物理不可能的值)。Rust 侧以 `units::mem_bytes_ratio`(分子/分母)为唯一真源,`units::mem_bytes` 做四舍五入到整字节,`mem_multiplier` 由它派生。
   - **bf16/fp8 的 parity 金标准测不出这类 bug**(它们的每元素字节数是整数)——所以 int4 必须有独立用例:见 `analyze.rs::tests::int4_matches_live_genz_output`(与真实 GenZ 输出逐位对齐)。
   - GenZ 侧字节数是**浮点**(`operator_base.py` 里 element count × float multiplier),Rust 侧取整字节;相对误差 < 1 B,远低于 1% 的 parity 容差。
3. **算子代数**(`GenZ/operators.py`):
   - GEMM dims [B,M,N,K]:tensors a=(B,N,K), w=(M,K), o=(B,N,M);MACs=B·M·N·K
   - Logit dims [B,H,M,N,D,Hkv]:a=(B,H,M,D), w=(B,Hkv,N,D), o=(B,H,M,N);MACs=B·H·M·N·D
   - Attend dims 同上:a=(B,H,M,N), w=(B,Hkv,N,D), o=(B,H,M,D);MACs=B·H·M·N·D
   - Sync:通信量(元素)= B·M·N(dims 前三个)
4. **代价**(`GenZ/operator_base.py::get_roofline`):
   - `t_compute = MACs × C_mult / op_rate`,再 `/ceff`
   - `t_mem = Σ tensor_bytes(loc) / BW(loc)`,再 `/meff`(on-chip 用 `onchip_bw`,默认 18000 GiB/s;off-chip 用 `mem_bw`)
   - `t_comm`(仅 Sync)再 `/comm_eff`
   - `t_exec = max(t_compute, t_mem, t_comm)`;**特例:MACs==0 时 t_mem 置 0**
5. **集合通信**(`GenZ/collective_times.py`,环形算法,lat 单位秒,data 字节):
   - AllReduce:`t = 5e-6 + 2(N−1)·lat + 2(N−1)·(data/N)/BW`
   - AllGather:`t = 5e-6 + (N−1)·lat + (N−1)·(data/N)/BW`
6. **驻留(内存 pin)规则**(`Models/attention.py`+`analyse_model.py`,MVP 取 `intermediate_on_chip=True` 分支):
   - prefill:GEMM 全 off-chip;Logit:输出 on-chip;Attend:输入 A on-chip(K/V 权重始终 off-chip)
   - decode:GEMM 与 Logit/Attend 都是 A、C on-chip,W off-chip
7. **算子序列**(每层,TP=T,sp=1;`Models/{attention,ffn,embedding}.py`):
   - prefill 层:QKV GEMM[M=(⌈H/T⌉+2⌈Hkv/T⌉)·Dq, N=S, K=D] → Logit[H′,S,S,Dq] → Attend[H′,S,S,Dq] → OutProj GEMM[M=D,N=S,K=H′·Dq] → AR[elems=S·D];FFN:up+gate GEMM[M=⌈Df/T⌉·fi, N=S, K=D]、down GEMM[M=D, N=S, K=⌈Df/T⌉] → AR[S·D]
   - decode 层:QKV[N=1];Logit Pre[H′,1,S_in,Dq]、Attend Pre;Logit Suf[H′,1,S_out,Dq]、Attend Suf;OutProj[N=1];AR[1·D];FFN 同上 N=1。**KV 读取 = in+out 上下文**
   - embedding:GEMM[M=D, N=S, K=⌈V/T⌉] + AR[S·D];输出头:GEMM[M=⌈V/T⌉, N=S, K=D] + **AllGather**[elems=S·V]
   - `fi`(num_ffi):Llama 系=2(up+gate 合并投影,Df=intermediate_size),Qwen1 系=1
8. **聚合**(`GenZ/analyse_model.py::get_summary_table`):Latency=Σ exec×层数;Weights=Σ GEMM 的 w 张量(不含 batch);KV Cache=Σ Logit/Attend 的 w 张量(**含 batch**;Logit.w=K,Attend.w=V,恰好合成 2·B·⌈Hkv/T⌉·ctx·Dq);吞吐=1000·bs/latency_ms。
9. **效率系数**:预定义系统默认 `ceff=meff=1`(`system_eff=1`);可选传入 <1 复现 GenZ 校准。
10. **Bb/beam**:MVP 固定 Bb=1(无 beam merge;GenZ 默认 Bb=4 仅用于 beam search 场景,MVP 不做)。

**内置数据**(来自 `Systems/system_configs.py` 与 `Models/Model_sets/*.py`,已核对):

| System | Flops(TFLOPS) | Mem(GB) | BW(GB/s) | ICN(GB/s) | ICN_LL(µs) |
|---|---|---|---|---|---|
| A100_40GB_GPU | 312 | 40 | 1600 | 150 | 1 |
| A100_80GB_GPU | 312 | 80 | 2039 | 150 | 1 |
| H100_GPU | 989 | 80 | 3400 | 450 | 1 |
| GH200_GPU | 1979 | 144 | 4900 | 450 | 1 |
| B100 | 3500 | 192 | 8000 | 900 | 0.25 |
| GB200 | 4500 | 192 | 8000 | 900 | 0.25 |
| TPUv4 | 275 | 32 | 1228 | 24 | 1 |
| TPUv5e | 197 | 16 | 820 | 50 | 1 |
| TPUv5p | 459 | 95 | 2765 | 450 | 1 |
| TPUv6 | 926 | 32 | 1640 | 100 | 1 |
| MI300X | 1307 | 192 | 5300 | 400 | 1 |
| MI325X | 1307 | 256 | 6000 | 400 | 1 |
| Gaudi3 | 1835 | 128 | 3675 | 300 | 1 |

模型(name, V, D, Df, fi, L, H, Hkv, Dq):
- meta-llama/Llama-3.1-8B: 128256, 4096, 14336, 2, 32, 32, 8, 128
- meta-llama/Llama-3.1-70B: 128256, 8192, 28672, 2, 80, 64, 8, 128
- meta-llama/Llama-3.1-405B: 128256, 16384, 53248(=3.25·D), 2, 126, 128, 8, 128
- meta-llama/Llama-3.2-1B: 128256, 2048, 8192, 2, 16, 32, 8, 64
- meta-llama/Llama-3.2-3B: 128256, 3072, 8192, 2, 28, 24, 8, 128
- meta-llama/Llama-2-7B: 32000, 4096, 11008, 2, 32, 32, 32, 128
- mistralai/Mistral-7B: 32000, 4096, 14336, 2, 32, 32, 8, 128
- Qwen/Qwen2.5-7B: 152064, 3584, 18944, 2, 28, 28, 4, 128
- Qwen/Qwen2.5-14B: 152064, 5120, 13824, 2, 48, 40, 8, 128
- Qwen/Qwen2.5-32B: 152064, 5120, 27648, 2, 64, 64, 8, 128
- mistralai/Mixtral-8x7B(MoE,MVP 标记 unsupported 不入表,留迭代)

**手算金标准(写进测试)**:
- Llama-3.1-8B 参数量 = 525,336,576(emb)+ 32×218,103,808(层)+ 525,336,576(head)= **8,029,995,008**;bf16 = 16,059,990,016 B = 14.9537 GiB
- KV/token(单序列)= 2·L·Hkv·Dq = 2·32·8·128 = 65,536 elem = 131,072 B(bf16)
- H100 prefill QKV(B=1,S=2048):MACs=6144·2048·4096=51,539,607,552;t_c=51,539,607,552/4.945e14=**104.23 µs**;bytes=92,274,688 B;t_m=92,274,688/3.650742e12=25.27 µs → exec=104.23 µs(compute-bound)
- H100 TP=8 AR(bf16,S=2048,D=4096,B=1):data=16,777,216 B;t=5e-6+14e-6+14·2,097,152/4.8318e11=**79.77 µs**

---

### Task 0: 环境与 workspace 脚手架

**Files:** Create `Cargo.toml`, `crates/analyzer/Cargo.toml`, `crates/analyzer/src/lib.rs`, `.gitignore`, `rustfmt.toml`

**Step 1:** 确认工具链:

```bash
rustup target add wasm32-unknown-unknown
cargo install trunk --locked 2>/dev/null | tail -1 || echo "trunk already installed"
trunk --version
```
Expected: trunk 版本号输出。

**Step 2:** 根 `Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = ["crates/analyzer", "crates/web"]

[workspace.package]
edition = "2021"
version = "0.1.0"

[profile.release]
opt-level = "z"
lto = true
```

`crates/analyzer/Cargo.toml`:

```toml
[package]
name = "analyzer"
edition.workspace = true
version.workspace = true

[dependencies]
```

`crates/analyzer/src/lib.rs` 暂时:`pub fn placeholder() {}`

`.gitignore`:`/target`,`/dist`。`rustfmt.toml`:`max_width = 100`

**Step 3:** 验证 `cargo build` 通过(web crate 在 Task 9 才创建,先从 members 移除)。

**Step 4:** Commit:`chore: workspace scaffold`

---

### Task 1: units.rs — 精度乘数与单位换算(TDD)

**Files:** Create `crates/analyzer/src/units.rs`; Modify `crates/analyzer/src/lib.rs`; Test `crates/analyzer/src/units.rs`(inline #[cfg(test)])

**Step 1: 写失败测试**

```rust
use crate::units::*;

#[test]
fn bit_multipliers_match_genz() {
    assert_eq!(compute_multiplier(Bits::Fp32), 2.0);
    assert_eq!(compute_multiplier(Bits::Bf16), 1.0);
    assert_eq!(compute_multiplier(Bits::Fp8), 0.5);
    assert_eq!(compute_multiplier(Bits::Int4), 0.25);
    assert_eq!(mem_multiplier(Bits::Bf16), 2.0);
    assert_eq!(mem_multiplier(Bits::Fp8), 1.0);
    assert_eq!(mem_multiplier(Bits::Int4), 0.5);
    assert_eq!(mem_multiplier(Bits::Fp32), 4.0);
}

#[test]
fn bw_uses_binary_prefix() {
    // GenZ: 3400 "GB/s" 实为 GiB/s
    assert_eq!(bw_gib_to_bytes(3400.0), 3400.0 * 1_073_741_824.0);
    assert_eq!(mem_gb_to_bytes(80.0), 80.0 * 1024.0 * 1_048_576.0);
}
```

**Step 2:** `cargo test -p analyzer` → Expected FAIL(未定义)。

**Step 3: 实现**

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bits { Fp32, Bf16, Fp8, Int8, Int4, Fp4, Int2 }

impl Bits {
    pub fn label(self) -> &'static str {
        match self { Self::Fp32=>"fp32", Self::Bf16=>"bf16", Self::Fp8=>"fp8",
            Self::Int8=>"int8", Self::Int4=>"int4", Self::Fp4=>"fp4", Self::Int2=>"int2" }
    }
}

/// GenZ compute_multiplier: 相对 bf16 峰值算力的时间折算
pub fn compute_multiplier(b: Bits) -> f64 {
    match b { Bits::Fp32=>2.0, Bits::Bf16=>1.0, Bits::Fp8=>0.5, Bits::Int8=>0.5,
        Bits::Int4=>0.25, Bits::Fp4=>0.25, Bits::Int2=>0.125 }
}
/// 字节/元素
pub fn mem_multiplier(b: Bits) -> f64 {
    match b { Bits::Fp32=>4.0, Bits::Bf16=>2.0, Bits::Fp8=>1.0, Bits::Int8=>1.0,
        Bits::Int4=>0.5, Bits::Fp4=>0.5, Bits::Int2=>0.25 }
}

pub const TERA: f64 = 1e12;           // FLOP/s 的 SI 前缀
pub const GIB: f64 = 1_073_741_824.0; // 2^30,GenZ 带宽前缀
pub fn bw_gib_to_bytes(g: f64) -> f64 { g * GIB }
pub fn mem_gb_to_bytes(gb: f64) -> f64 { gb * 1024.0 * 1_048_576.0 } // GenZ: GB→MB→B 均为二进制
pub fn tflops_to_ops_per_sec(t: f64) -> f64 { t * TERA / 2.0 } // MAC/s
```

lib.rs 加 `pub mod units;`

**Step 4:** `cargo test -p analyzer` → PASS。**Step 5:** Commit `feat(analyzer): units and precision multipliers ported from GenZ`

---

### Task 2: 数据表 — systems.rs 与 models.rs(TDD)

**Files:** Create `crates/analyzer/src/npu.rs`(NpuSpec+系统表), `crates/analyzer/src/model.rs`(ModelConfig+模型表,先只放类型与表); Test inline

**Step 1: 失败测试**

```rust
#[test]
fn llama31_8b_param_count() {
    let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
    assert_eq!(m.total_params(), 8_029_995_008);
    assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 131_072.0);
}

#[test]
fn h100_spec() {
    let s = systems::get("H100_GPU").unwrap();
    assert_eq!(s.flops_tflops, 989.0);
    assert_eq!(s.mem_bw_gib, 3400.0);
    assert_eq!(s.mem_size_gb, 80.0);
    assert_eq!(s.icn_latency_us, 1.0);
}
```

**Step 2:** FAIL 确认。**Step 3: 实现**(数值照抄上方表格;`total_params` = emb V·D + L·[(H+2Hkv)·Dq·D + D·H·Dq + fi·Df·D + D·Df] + head V·D,全 u64;`kv_bytes_per_token` = 2·L·Hkv·Dq·mem_mult)

```rust
pub struct NpuSpec {
    pub name: &'static str,
    pub flops_tflops: f64,   // bf16 峰值 FLOP/s
    pub mem_size_gb: f64,    // GenZ 二进制 GB
    pub mem_bw_gib: f64,
    pub icn_bw_gib: f64,
    pub icn_latency_us: f64,
    pub onchip_bw_gib: f64,  // 默认 18000
    pub eff_compute: f64, pub eff_mem: f64, pub eff_comm: f64, // 默认 1.0
}
pub struct ModelConfig {
    pub name: &'static str,
    pub vocab_size: u64, pub hidden_size: u64, pub intermediate_size: u64,
    pub num_ffi: u64, pub num_decoder_layers: u64,
    pub num_attention_heads: u64, pub num_key_value_heads: u64, pub head_dim: u64,
}
```

`systems::get(name) -> Option<NpuSpec>`(表含上方 13 个系统);`models::get(name) -> Option<&ModelConfig>`(表含上方 10 个 dense 模型)。

**Step 4:** PASS。**Step 5:** Commit `feat(analyzer): built-in model and system tables`

---

### Task 3: Op 类型与算术(TDD)

**Files:** Create `crates/analyzer/src/ops.rs`; Test inline

**Step 1: 失败测试**(用手算金标准)

```rust
#[test]
fn gemm_tensor_algebra() {
    // QKV prefill, Llama-3.1-8B, S=2048, B=1: m=6144,n=2048,k=4096
    let op = Op::Gemm { name: "QKV", m: 6144, n: 2048, k: 4096, res: Residency::ALL_OFF };
    let t = op.tensors(1);
    assert_eq!(op.macs(1), 51_539_607_552);
    assert_eq!(t.w_bytes(Bits::Bf16), 6144 * 4096 * 2);
    assert_eq!(t.total_bytes(Bits::Bf16), 92_274_688);
}

#[test]
fn attn_tensor_algebra() {
    // Logit prefill: H'=32, M=N=8, D=64, Hkv=8, B=2
    let op = Op::Attn { name: "Logit", is_logit: true, h: 32, m: 8, n: 8, d: 64, hkv: 8, res: Residency { a_on: false, w_on: false, o_on: true } };
    assert_eq!(op.macs(2), 2 * 32 * 8 * 8 * 64);
    // K 张量 (B, Hkv, N, D)
    assert_eq!(op.tensors(2).w_bytes(Bits::Bf16), 2 * 8 * 8 * 64 * 2);
}
```

**Step 2:** FAIL。**Step 3: 实现**

```rust
#[derive(Clone, Copy)]
pub struct Residency { pub a_on: bool, pub w_on: bool, pub o_on: bool }
impl Residency { pub const ALL_OFF: Self = Self { a_on: false, w_on: false, o_on: false }; }

pub enum Op {
    Gemm { name: &'static str, m: u64, n: u64, k: u64, res: Residency },
    Attn { name: &'static str, is_logit: bool, h: u64, m: u64, n: u64, d: u64, hkv: u64, res: Residency },
    Sync { name: &'static str, coll: Collective, elems: u64, nodes: u32 }, // elems 不含 batch
}
pub enum Collective { AllReduce, AllGather }

pub struct Tensors { pub a: u64, pub w: u64, pub o: u64 } // 元素数
impl Tensors { pub fn total_bytes(self, b: Bits) -> u64 { /* (a+w+o)*mem_multiplier, u64 饱和转 f64 前算 */ } ... }

impl Op {
    pub fn macs(&self, batch: u64) -> u64 { ... }      // Gemm: B·m·n·k; Attn: B·h·m·n·d; Sync: 0
    pub fn tensors(&self, batch: u64) -> Tensors { ... } // 按"关键事实 3"
    pub fn weight_elems(&self) -> u64 { ... }            // 不含 batch 的 w 元素(Weights 统计)
}
```

**Step 4:** PASS。**Step 5:** Commit `feat(analyzer): operator algebra`

---

### Task 4: roofline 计时代价(TDD)

**Files:** Create `crates/analyzer/src/roofline.rs`; Modify `lib.rs`; Test inline

**Step 1: 失败测试**(金标准:104.23 µs / 25.27 µs)

```rust
#[test]
fn h100_qkv_prefill_roofline() {
    let s = systems::get("H100_GPU").unwrap();
    let op = Op::Gemm { name: "QKV", m: 6144, n: 2048, k: 4096, res: Residency::ALL_OFF };
    let c = cost(&op, &s, Bits::Bf16, 1);
    assert!((c.compute_s * 1e6 - 104.23).abs() < 0.02);
    assert!((c.memory_s * 1e6 - 25.27).abs() < 0.02);
    assert!((c.exec_s * 1e6 - 104.23).abs() < 0.02);
    assert_eq!(c.bound, Bound::Compute);
}
```

**Step 2:** FAIL。**Step 3: 实现**(严格按"关键事实 4",含 MACs==0→mem=0 特例)

```rust
pub enum Bound { Compute, Memory, Comm }
pub struct OpCost { pub compute_s: f64, pub memory_s: f64, pub comm_s: f64,
                    pub exec_s: f64, pub bound: Bound }
pub fn cost(op: &Op, sys: &NpuSpec, bits: Bits, batch: u64) -> OpCost
```

**Step 4:** PASS。**Step 5:** Commit `feat(analyzer): roofline op costing`

---

### Task 5: comm.rs — 集合通信公式(TDD)

**Files:** Create `crates/analyzer/src/comm.rs`; Test inline

**Step 1: 失败测试**(金标准 79.77 µs)

```rust
#[test]
fn h100_tp8_allreduce() {
    let s = systems::get("H100_GPU").unwrap();
    let data = 2048.0 * 4096.0 * 2.0; // bf16 bytes
    let t = all_reduce_s(data, 8, s);
    assert!((t * 1e6 - 79.77).abs() < 0.02);
}
#[test]
fn degenerate() {
    let s = systems::get("H100_GPU").unwrap();
    assert_eq!(all_reduce_s(0.0, 8, s), 0.0);
    assert_eq!(all_reduce_s(1024.0, 1, s), 0.0);
}
```

**Step 2:** FAIL。**Step 3: 实现**("关键事实 5"两式;`all_gather_s` 同理)。**Step 4:** PASS。**Step 5:** Commit `feat(analyzer): ring collective formulas`

---

### Task 6: 算子序列生成(TDD)

**Files:** Modify `crates/analyzer/src/model.rs`(加 `prefill_ops`/`decode_ops`); Test inline

**Step 1: 失败测试**

```rust
#[test]
fn llama8b_prefill_op_shapes() {
    let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
    let ops = prefill_ops(m, 2048, 1);
    // 每层 7 算子 + emb(2) + head(2);首层切片验证:
    let qkv = &ops[2]; // emb GEMM, emb AR 之后第一个
    match qkv { Op::Gemm { m, .. } => assert_eq!(*m, 6144), _ => panic!() }
    assert_eq!(ops.len(), 2 + 32 * 7 + 2);
    // 权重元素合计 == total_params
    assert_eq!(ops.iter().map(|o| o.weight_elems().unwrap_or(0)).sum::<u64>()
               + /* attn 无权重 */, m.total_params());
}

#[test]
fn tp8_shards_qkv() {
    let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
    let ops = prefill_ops(m, 2048, 8);
    // QKV m = (⌈32/8⌉+2·⌈8/8⌉)·128 = (4+2)·128 = 768
    match &ops[2] { Op::Gemm { m, .. } => assert_eq!(*m, 768), _ => panic!() }
}

#[test]
fn decode_reads_in_plus_out_kv() {
    let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
    let ops = decode_ops(m, 2048, 256, 1);
    // Logit Pre n = 2048, Logit Suf n = 256;N=1 的 GEMV
}
```

**Step 2:** FAIL。**Step 3: 实现**(严格按"关键事实 6/7";驻留规则写死为 prefill/decode 两套;`⌈⌉` 用整型 ceil-div helper)

**Step 4:** PASS。**Step 5:** Commit `feat(analyzer): prefill/decode operator graphs with TP sharding`

---

### Task 7: analyze.rs — 聚合与 Report(TDD)

**Files:** Create `crates/analyzer/src/analyze.rs`; Modify `lib.rs`(导出公共 API); Test inline

**Step 1: 失败测试**

```rust
#[test]
fn llama8b_memory_report() {
    let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
    let s = systems::get("H100_GPU").unwrap();
    let a = Analysis { batch_size: 1, input_tokens: 2048, output_tokens: 256, tp: 1, bits: Bits::Bf16 };
    let r = analyze(m, s, &a).unwrap();
    assert!((r.weight_bytes / GIB - 14.9537).abs() < 0.001);
    // KV @ ctx 2304, 单序列 = 2304 * 131072 B = 288 MiB
    assert!((r.kv_bytes_per_seq / GIB - 0.28125).abs() < 1e-3);
    assert!(r.fits_in_memory);
    // decode TPOT 与 prefill TTFT 同量级合理区间(粗检,防回归):
    assert!(r.ttft_ms > 1.0 && r.ttft_ms < 200.0);
    assert!(r.tpot_ms > 0.5 && r.tpot_ms < 100.0);
}

#[test]
fn rejects_invalid() {
    // kv_heads > heads → Err
}
```

**Step 2:** FAIL。**Step 3: 实现**

```rust
pub struct Analysis { pub batch_size: u64, pub input_tokens: u64,
                      pub output_tokens: u64, pub tp: u32, pub bits: Bits }
pub struct Report {
    pub ttft_ms: f64, pub tpot_ms: f64,
    pub prefill_throughput_tps: f64, pub decode_throughput_tps: f64,
    pub weight_bytes: f64, pub kv_bytes: f64, pub kv_bytes_per_seq: f64,
    pub total_bytes: f64, pub fits_in_memory: bool, pub mem_size_bytes: f64,
    pub per_op: Vec<OpStat>,   // 聚合到唯一算子名(×层数)
}
pub struct OpStat { pub name: String, pub macs: u64, pub bytes: u64,
                    pub ms: f64, pub bound: Bound,
                    pub intensity: f64 /* FLOP/B */, pub attained_flops: f64 }
pub fn analyze(m: &ModelConfig, s: &NpuSpec, a: &Analysis) -> Result<Report, AnalysisError>
```

实现:prefill_report = Σ cost(prefill_ops(S=in));decode_report = Σ cost(decode_ops(S=in, out));KV 用 decode 上下文(in+out)且含 batch("关键事实 8");OOM 判断 `weight+kv > mem_size×tp 分片后每卡容量`——按 GenZ:每卡容量 vs (weights+kv)/tp。`AnalysisError` 枚举:InvalidConfig(String)。**Step 4:** PASS。**Step 5:** Commit `feat(analyzer): end-to-end analysis report`

---

### Task 8: GenZ parity 基准(尽力而为)

**Files:** Create `tools/gen_parity.py`, `crates/analyzer/tests/parity.rs`, `crates/analyzer/tests/fixtures/parity.json`

**Step 1:** 写 `tools/gen_parity.py`:在 venv 中 `pip install git+https://github.com/astra-sim/GenZ-LLM-Analyzer.git`,对 ~20 组配置(模型×系统×tp×bits×batch×in/out)调用 `prefill_modeling`/`decode_modeling`(Bb=1 参数不存在则用默认并除回),把 `{config, ttft_ms, tpot_ms, weights_mb, kv_mb}` 写入 fixtures JSON。

**Step 2:** 运行 `python tools/gen_parity.py`。**若网络/安装失败**:在 PR/提交信息中记录,parity 测试标记 `#[ignore = "fixtures not generated"]`,Task 7 的手算金标准仍是正确性锚点;此任务可在网络恢复后重跑。

**Step 3:** `crates/analyzer/tests/parity.rs`:读 fixtures,逐条 `assert!((got-exp)/exp < 0.01)`(1% 容差)。

**Step 4:** `cargo test -p analyzer` 全绿。**Step 5:** Commit `test(analyzer): GenZ parity fixtures`

---

### Task 9: web crate 脚手架 + 冒烟

**Files:** Create `crates/web/Cargo.toml`, `crates/web/src/main.rs`, `crates/web/index.html`, `crates/web/Trunk.toml`; Modify 根 `Cargo.toml`(members 加回 web)

**Step 1:** `crates/web/Cargo.toml`:

```toml
[package]
name = "web"
edition.workspace = true
version.workspace = true

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
leptos = { version = "0.8", features = ["csr"] }
wasm-bindgen = "0.2"
serde = { version = "1", features = ["derive"] }
serde-wasm-bindgen = "0.6"
analyzer = { path = "../analyzer" }

[dev-dependencies]
wasm-bindgen-test = "0.3"
```

`index.html`:

```html
<!DOCTYPE html>
<html><head><meta charset="utf-8"/><title>LLM Roofline Analyzer</title>
<link data-trunk rel="css" href="style.css"/></head>
<body><div id="app"></div>
<script type="module">import init from './pkg/web.js'; init();</script></body></html>
```

`src/main.rs`:最小 App(标题 + 一个绑定 Signal 的数字显示)。

**Step 2:** `cargo build -p web --target wasm32-unknown-unknown` 通过;`trunk build --dry-run` 不报错。

**Step 3:** 冒烟测试 `crates/web/src/lib_smoke.rs` 或 main 内 `#[cfg(test)]`:`analyze()` 在 wasm 下跑 Llama-8B/H100 返回 Ok(`wasm-bindgen-test`;用 `cargo test -p web --target wasm32-unknown-unknown`,需 `wasm-bindgen-test-runner`)。若 runner 安装受阻,记录并以 `trunk serve` 手动冒烟替代(打开页面看到指标即通过)。

**Step 4:** Commit `feat(web): leptos scaffold + wasm smoke`

---

### Task 10: EChart 组件(vendored)

**Files:** Create `crates/web/assets/js/echarts.min.js`(下载), `crates/web/assets/js/glue.js`, `crates/web/src/echart.rs`; Modify `index.html`(加两个 `<script data-trunk>` 或 copy-to-dist)

**Step 1:** `curl -L --retry 5 -o crates/web/assets/js/echarts.min.js https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js`(校验大小 ≈ 1MB)。Trunk.toml 配 copy-dir。

`glue.js`:

```js
window.rfInitChart = (el, option) => { const c = echarts.init(el); c.setOption(option); return c; };
window.rfUpdateChart = (c, option) => c.setOption(option, true);
window.rfResizeChart = (c) => c.resize();
```

**Step 2:** `echart.rs`:组件 `<EChart option: Memo<Option<JsValue>>>`,`on_mount` 调 `rfInitChart` 存 `RwSignal<JsValue>`,`Effect` 里 option 变化时 `rfUpdateChart`;`on_cleanup` dispose。serde-wasm-bindgen 把 `analyzer` 输出转 JsValue。

**Step 3:** 手动验证:`trunk serve`,放一个写死 option 的柱状图能渲染、resize 正常。**Step 4:** Commit `feat(web): echarts wrapper component`

---

### Task 11: 应用状态 + 参数面板 + 指标卡

**Files:** Create `crates/web/src/app.rs`, `crates/web/src/state.rs`, `crates/web/src/panels.rs`; Modify `main.rs`

**Step 1: state.rs**:`AppCtx` 全局信号集(model_key/system_key: RwSignal<&'static str>、custom_model/custom_system: RwSignal<Option<…>>、batch/in/out: RwSignal<u64>、tp: RwSignal<u32>、bits: RwSignal<Bits>)+ `Memo<Result<Report, String>>`(调 `analyzer::analyze`,Err→中文就地提示)。

**Step 2: panels.rs**:顶栏下拉(模型/系统/精度/TP 1-8)、左侧滑块+数字输入(batch 1-256、in 256-32768 步长 256、out 64-4096 步长 64)。全部 `on:input` 直写 Signal。

**Step 3: app.rs**:布局骨架(顶栏/左栏/右侧内容),指标卡 4 张:TTFT(ms)、TPOT(ms)、吞吐(tok/s=1000·bs/tpot)、显存(GB + 权重/KV 拆分);`fits_in_memory==false` 时卡片红边 + "OOM:需要 X GB / 可用 Y GB"。

**Step 4:** `trunk serve` 手动验证:改 batch → 指标即时变化;选 405B + A100_40GB → 出现 OOM 红标。**Step 5:** Commit `feat(web): state, parameter panels, metric cards`

---

### Task 12: Roofline 图

**Files:** Create `crates/web/src/charts/roofline.rs`

**Step 1:** 由 `Report.per_op` 构造 ECharts option:x=FLOP/Byte(log 轴),y=attained FLOP/s(log 轴);两个 line series 画 roofline(ridge 点 = peak_flops/(BW·eff));scatter series = 各算子(气泡大小∝ms,颜色按 bound)。峰值线数据直接由 NpuSpec 算,无需 analyzer 改动。

**Step 2:** 手动验证:H100 + Llama-8B,decode 模式下 GEMV 算子应落在 memory-bound 区(斜线段),prefill GEMM 在平台段。**Step 3:** Commit `feat(web): roofline chart`

---

### Task 13: 逐算子分解图 + KV 增长曲线

**Files:** Create `crates/web/src/charts/breakdown.rs`, `crates/web/src/charts/kv_growth.rs`

**Step 1:** breakdown:堆叠柱(prefill/decode 两柱 × 类别:QKV/Attn/OutProj/FFN/Embedding/Head/Comm),数据来自 per_op 按类聚合;下方明细表(名称/MACs/GB/ms/bound)用 Leptos `<For>` 渲染,可折叠(`<details>`)。

**Step 2:** kv_growth:x=上下文 0→in+out(64 点),y=权重+KV(GB)与每卡容量水平线;公式 `weight + kv_per_seq·bs·ctx`,UI 本地循环(微秒级)。

**Step 3:** 手动验证三条曲线与指标卡数字一致(同 ctx 点)。**Step 4:** Commit `feat(web): breakdown and kv growth charts`

---

### Task 14: 自定义模型/系统编辑器

**Files:** Create `crates/web/src/editors.rs`; Modify `panels.rs`

**Step 1:** 模型下拉加 "自定义…",选中展开表单(V/D/Df/fi/L/H/Hkv/Dq 数字输入);系统同理(Flops/Mem/BW/ICN/lat + 三效率)。编辑写 `custom_*` 信号;`Memo` 里 custom 优先。表单校验(kv≤H 等)错误就地红字。

**Step 2:** 手动验证:自定义 H=32/Hkv=16 与内置等价配置输出一致;非法值(Hkv=33)显示错误不 panic。**Step 3:** Commit `feat(web): custom model and system editors`

---

### Task 15: 样式、README、CI

**Files:** Create `crates/web/assets/style.css`, `.github/workflows/ci.yml`, `README.md`; Modify 各组件 class

**Step 1:** CSS:深色主题、三区 grid(240px | 1fr)、指标卡 flex、表格样式;不引第三方 CSS 框架(YAGNI)。

**Step 2:** README:项目简介、公式说明(引用 GenZ 移植事实表)、`cargo test -p analyzer`、`trunk serve`、部署 Pages 说明、与 GenZ 的差异(MVP 范围)。

**Step 3:** CI:ubuntu-latest,`cargo test -p analyzer --workspace`、`cargo build -p web --target wasm32-unknown-unknown`、`trunk build`(缓存 ~/.cargo 与 trunk)。

**Step 4:** 本地全量验证:`cargo test && cargo clippy --workspace && cargo fmt --check && trunk build`。**Step 5:** Commit `chore: styling, readme, ci`

---

### Task 16: GitHub Pages 发布

**Step 1:** 仓库建 GitHub 远端(用户操作);CI 加 pages deploy job(上传 `dist/` artifact → actions/deploy-pages)。
**Step 2:** 验证线上 URL 打开、指标与本地一致。**Step 3:** Commit `ci: pages deploy`

---

## 执行注意

- 全程 @superpowers:test-driven-development:Task 1-7 每个先写失败测试再实现;Task 9-14 无法单测的 UI 以"手动验证步骤"代替,验证结果写进提交信息。
- 公式疑问一律回查本文件"关键事实"节与 GenZ 源文件(路径已注明),不要凭感觉改。
- 每个 Task 结束 commit;发现设计文档冲突时,以实现事实回改设计文档并单独 commit。

---

## 2026-12-05 代码审查后的变更(MVP 之后)

一次全量代码审查 + UI/README 重做,记录在此以便追溯。**建模公式本身未改** ——
parity 金标准仍是权威。

### 修掉的缺陷

| 缺陷 | 根因 | 修法 |
|---|---|---|
| **int4/int2/fp4 的字节数被截断为 0** 🔴 | `mem_multiplier(bits) as u64`:0.5 → 0、0.25 → 0 | `units::mem_bytes_ratio`(有理数)为唯一真源 + `units::mem_bytes` 四舍五入;见「关键事实」第 2 条 |
| **CI 是红的** 🔴 | `web/src/charts/breakdown.rs` 2 处 `needless_range_loop` | 改迭代器写法 |
| **`kv_bytes_per_seq` 与 decode 算子口径不一致** 🔴 | 闭式用 `output_tokens`,算子用 `output_tokens.max(1)` | 两者共用 `out`;元素数公式下沉到 `ModelConfig::kv_elems_per_token()` 单一真源 |
| **溢出保护只做了一半** 🟡 | 累加 `checked_add`,但单算子乘法是裸乘(release 静默回绕) | 全链路 `saturating_mul` + `u64::MAX` 饱和哨兵 → 显式 `AnalysisError::Overflow` |
| **除零 / 退化输入无防护** 🟡 | `flops_tflops=0` → inf → 吞吐静默变 0 | `Analysis::validate` 增校验模型结构、系统规格、规模上限 |
| **层数失控会吃光内存** 🟡 | 算子图按层展开,`num_decoder_layers` 无上限 | 新增 `MAX_DECODER_LAYERS = 1024` |
| **展示层按算子名猜类别** 🟢 | `breakdown.rs` 字符串匹配 + 「其他」兜底 | 下沉为 `analyzer::ops::OpCategory`(仅 `Op::Gemm` 带字段,`Attn`/`Sync` 由变体决定,结构上无法错标) |
| **明细表行序随机跳动** 🟢 | 聚合器是 `HashMap`(随机种子),排序只按 ms | 加 phase/name tiebreaker |

### 新增

- `crates/web/src/presets.rs` —— 8 个一键预设场景
- `crates/web/src/summary.rs` —— 结果摘要纯文本
- `crates/web/src/clipboard.rs` —— 剪贴板(wasm_bindgen FFI,不引入新依赖)
- 指标卡副标题、模型概要面板、7 档精度、`@media print` 样式、内联 SVG favicon

### 文档纠正

- README 里**每个模型的 KV/token 都少了一半**(8B 写 64 KiB,实际 128 KiB);
  用 parity fixture 交叉验证:128 KiB × 2304 = 288 MiB ✓
- 405B 参数量写成 "45.9 B"(实际 405.8 B);parity 案例数写成 22(实际 21)

---

## 2026-12-05 第二轮审查后的变更(浏览器实测)

第二轮是全量审查 + **无头浏览器实测**(Playwright 读 ECharts 布局、`page.pdf()` 走真实
打印管线)。建模公式仍未动 —— parity 金标准照旧是权威;问题全部在展示层与库 API 边界。

### 修掉的缺陷

| 缺陷 | 根因 | 修法 |
|---|---|---|
| **分解图 Decode 面板是悬空碎条、量程不独立** 🔴 | 两个面板的系列共用 `"stack": "total"`:ECharts 按「stack id + 类目索引」堆叠,与 x 轴无关,Decode 的段被叠到 Prefill 的值之上(数值全对,错的只是布局,单测测不出) | 每个面板独立 stack id(`panel{col}`),合计伪系列跟随本面板;回归守卫:`series_on_different_panels_never_share_a_stack_id` |
| **CI 第一步(fmt)是红的** 🔴 | 新增的 `readme_catalog.rs` 没格式化 | `cargo fmt --all` |
| **0 值的「通信」被画成红线** 🟡 | `barMinHeight: 2` 对 0 值也生效 | 去掉 `barMinHeight` |
| **KV 增长曲线与显存卡对不上** 🟡 | `kv_rate` 用 `kv_bytes_per_seq / tp` 均分估算;TP 不整除 Hkv 时(Qwen2.5-7B@TP8)只有显存卡的 59% | 速率直接取 `report.kv_bytes / ctx_len`(每卡、含 batch、ceil 分片),签名去掉 batch/tp;新增 Qwen7B@TP8 用例 |
| **Roofline 气泡浮在屋顶上方** 🟡 | 强度按**总流量**算,驻留片上的张量不过片外带宽却被计入分母(prefill Logit/Attend 2.28×) | `OpStat` 新增 `offchip_bytes`,`intensity` = FLOP / 片外字节;守卫:`every_plotted_point_lies_on_or_below_the_roof` |
| **tooltip「17.4 ms ms」「5.02 GiB B」且不换行** 🟡 | 格式串里的字面单位与 `fmt` 自带单位叠加;`\n` 在 `white-space:nowrap` 的容器里被折叠;字符串模板 `{b}` 还会把 `<br/>` 转义成文本 | 去掉字面单位、MACs 用 `fmt::macs`;改 `<br/>` + 不转义的函数 formatter(`fn:nameTip`) |
| **打印时图表白底浅字** 🟡 | canvas 里的文字颜色由 glue.js 注入,`@media print` 管不到 canvas 内部 | `LIGHT_BASE` + `beforeprint`/`afterprint` 切换并 `flush()`;宽度贴合挂在 `matchMedia('print')` 的 change 上(实测 `beforeprint` 触发时布局仍是屏幕布局);`ResizeObserver` 兜底 |
| **复制被拒仍显示「已复制 ✓」** 🟡 | 异步 Clipboard API 的 rejection 被吞,「已发起」当成「已成功」 | `rfCopyText(text, done)` 回调真实结果(异步被拒 → 回退 `execCommand`,两条路都失败才报 false);Rust 侧 `Closure::once_into_js`,按钮三态 |
| **`prefill_ops`/`decode_ops` 在 `tp=0` 时 panic 信息不明** 🟡 | `div_ceil` 的「divisor of zero」,无文档 | `assert!(tp >= 1)` + `# Panics` 文档 + `should_panic` 测试 |
| **`tp` 没有上限** 🟡 | `validate` 只查 `tp >= 1`;`tp = u32::MAX` 不报错地算出 TTFT ≈ 5.6×10⁸ ms | 新增 `MAX_TP = 1024` 并导出 |
| **错误原因是英文,混在中文横幅里** 🟢 | `reason` 一开始就写的英文 | 全部改中文(与 `Display` 一致);守卫:`invalid_config_reasons_are_in_chinese` |

### 新增 / 改进

- `OpStat::offchip_bytes`(roofline 横轴的分母)、`MAX_TP`
- README **系统表**守卫(`readme_system_table_matches_code`):17 款芯片的峰值 / 显存 /
  带宽 / 互联 / 链路延迟脚注,中英两份都钉在 `systems::SYSTEMS` 上
  (峰值换算用整数四舍五入:1835 TF = 1.835 PF 应进位成 1.84,f64 的 `{:.2}` 会给 1.83)
- ceil 分片口径的独立闭式守卫:`kv_heads_shard_up_when_tp_does_not_divide`
  (Qwen2.5-7B@TP8 每卡 KV = 8,455,716,864 B,是均分值的 2 倍)。内置 parity fixture 里
  TP 都整除 Hkv,此前没有任何用例钉住 ⌈Hkv/tp⌉ —— 独立复审指出图表侧用例的断言自指后补上
- `OpCategory` 的编译期提醒(新增变体时 `breakdown.rs` 里的 match 不再穷尽、编译失败,
  提醒顺手补 `CATEGORIES`;漏补仍有运行时 `expect` 与单测兜底)
- glue.js:`applyDefaults` 支持数组(多轴图的主题色此前没被注入)、ResizeObserver 自适应
- 去掉死标记 `<div id="app">`(`mount_to_body` 直接挂 body);`kv_heads_invalid` 改为纯谓词并被表单复用
- `tools/gen_parity.py`:采集失败时打印 GenZ 的 stderr(三种失败路径都可读)、矩阵加一行
  Qwen2.5-7B@TP8(钉住 ceil 分片口径);`print_summary` 去掉硬编码的案例数
- TPOT 卡副标题改为「decode {out} tok × {batch} seq」(原文案读起来像「每步 N token」)

### 未做(留给后续)

- parity fixture 仍是 21 组:矩阵已 28 行,需在能跑 GenZ 的环境里执行
  `tools/refresh_parity.py` 重新生成并同步 README
- 字体的 OFL 许可文本未随仓库分发;CI 未加 `cargo audit` / `concurrency`

## 2026-12-05 第三轮审查后的变更(三路并行审查 + 精简 + 界面重做)

三路审查在各自的隔离 worktree 里并行进行(analyzer 核心 / web crate / 资源+工具+文档),
**均无 Critical**:建模公式与 parity 口径未动。问题集中在展示层的「静默缺失」、
跨语言契约无守卫、文档/API 面与行为不符。同轮按要求精简了无用代码并重做了界面布局。

### 界面(布局重做)

- **面板头统一**:图表的标题 / 副标题 / 状态标签改由 HTML 渲染(`.panel` / `.panel-head`),
  option 不再内嵌 `title` —— canvas 里的文字不能换行、打印要整套换色,且与指标卡排版割裂。
  KV 面板的状态标签(容量内 / 超出容量)与说明行同出一个判定(`kv_growth::status`)。
- **顶栏**:CSS 网格,内容套与主区同宽的容器(此前顶栏全宽而主区居中,大屏左缘差 20px;
  实测 1440px 下 brand / sidebar 左缘同为 46px)。≤1100px 拆两行,≤900px 不吸顶,
  手机上模型下拉独占一行(顶栏高度从 630px 降到约 200px)。
- **侧栏**拆成独立面板(预设 / 规模参数 / 自定义编辑器);数字字段改为「标签 + 读数同一行、
  滑块在下」(编辑器的长字段名允许折行)。≤900px 顺序为 预设 → 结果 → 规模参数。
- **图表行** 3:2(原 2:1,KV 图在 900–1200px 只有 210–290px 宽),≤1280px 上下堆叠;
  分解图加 `barMaxWidth`、去掉单类目轴两端无意义的刻度、合计标注抬离柱顶。
- **可访问性**:键盘焦点改实色 2px 描边(原 13% alpha 光环对比度约 1.2:1);等宽字体栈
  (CSS 与 glue.js)加 CJK 回退;标题层级 h1 → h2;`<main>` 地标、错误横幅 `role="alert"`、
  复制结果 `aria-live`;`<noscript>`;`lang="zh-CN"`。
- **动效**:入场动画只在首屏演一次(内容区每次重算都会重建节点,此前拖滑块时卡片持续淡入;
  glue.js 加载后给 `<html>` 打 `booted`);`prefers-reduced-motion` 下连延迟与 ECharts 的
  canvas 动画一并关闭。
- **打印**:改走普通块级流(grid / flex 容器跨页碎片化会把面板拉高出一大块空白);
  保留标题与「模型 · 系统 · TP · batch」配置行(此前整份 PDF 里没有模型名);折叠着的明细
  不再单独占一页;OOM 红边与警示红在纸面上用更深的红。默认配置下恰好 1 页。
- 预设按钮的选中态(`presets::is_active`)。

### 修掉的缺陷(审查发现)

| 缺陷 | 根因 | 修法 |
|---|---|---|
| **KV 图的容量线在「放得下」的正常情形下整条跑到图外** 🟡 | `yAxis` 只设 `min`,量程随曲线自适应到 ~18 GiB,容量线挂在 80 GiB | `yAxis.max` = 曲线末点 / 容量 / 权重取大再放余量;守卫 `y_axis_always_covers_capacity` |
| **图例里的「容量」是孤儿项** 🟡 | 图例 4 项、系列只有 3 个,渲染成灰显且点了没反应 | 容量线改为独立系列;守卫 `every_legend_item_has_a_series` |
| **roofline 横轴把 405B 的 FFN 气泡裁到图外** 🟡 | 上限写死 `1e4` 且范围只会收窄 | 纯按数据 decade 定范围;守卫 `axes_cover_every_plotted_point` |
| **百万级 MACs 显示成「0.00 G」** 🟡 | `fmt::macs` 只有 T / G 两档 | `params` / `macs` 合并为 `count`(整数 / M / G / T) |
| **`zero_intensity_ops_excluded` 是空转测试** 🟡 | 场景用 TP=1(没有通信算子,循环体不执行);取算子名用 `lines()` 解析 `<br/>` 文本,比较恒不相等 | TP=8 场景 + 断言被排除集合非空 + 按「 · 」取算子名 |
| **自定义表单每提交一个字段就整块重建,键盘焦点掉回 body** 🟡 | 动态子节点闭包直接读 `custom_model` | 「是否自定义」收进 `Memo<bool>` |
| **KV 头数填错时 8 个字段下面同时冒出同一句红字** 🟡 | `error` 闭包没看 `is_kv` | `is_kv &&` |
| **`"fn:NAME"` ↔ glue.js 的契约没有守卫** 🟡 | 拼错名字时 hydrate 把字符串原样交给 ECharts,刻度显示字面量 | `include_str!` 读 glue.js,扫描三张图 option 里的全部 `fn:` 引用(变异检查通过) |
| **1000px 宽滚动后侧栏被两行顶栏遮住** 🟡 | sticky 偏移写死 `4.8rem` | `--topbar-h` 按断点实测校准;守卫 [10e] |
| **打印丢掉了模型名 / 芯片名,OOM 红边被覆盖** 🟡 | print 规则整体隐藏顶栏与配置行 | 见「界面 → 打印」 |
| **glue.js 的 `C_FAINT` 与 CSS 令牌不一致,对比度 3.1:1** 🟡 | 手抄的色值漂了 | 统一为 `#758092`,注释写明必须与 style.css 同步 |
| **`refresh_parity.py --dry-run` 其实会落盘 fixture** 🟡 | 写盘发生在 `dry_run` 判断之前,README 却不改 | dry-run 只采集并打印 unified diff,不落盘、不跑 parity |
| **README 同步的三条替换里两条是静默 no-op** 🟡 | `re.sub` 不检查命中数 | 三处都 `subn` 并要求恰好一次;覆盖段落的终点改为第一个空行 |
| **`kv_bytes_per_seq` 的注释在 tp>1 时是错的,且无文档** 🟡 | 闭式用未分片的 Hkv,注释却写「必须与逐算子求和一致」 | 文档写明「单序列、整机、未分片」;TP=8 用例钉住它与每卡口径的关系 |
| **`MAX_DECODER_LAYERS` 声称与编辑器一致,实际各写一份** 🟡 | `editors.rs` 硬编码 1024 | web 直接引用 analyzer 常量;其余上限的注释写明「UI 刻意更紧,不绑定」 |
| **`prefill_throughput_tps` 名实不符且无消费者** 🟡 | 它是序列/秒而非 tok/s;README 数据流图却说它流入指标卡 | 删除字段,README 同步 |
| 字节格式化没有 B 档、不处理单位进位;吞吐不足 1 时显示「0」 🟢 | — | `bytes_units` 四舍五入顶到 1024 就升档;tps < 1 保留两位小数 |
| 屋顶线 tooltip 输出原始数值对;受限类型 tooltip 英文、表格中文 🟢 | — | `fn:roofTip`;文案合并到 `charts::{phase_label, bound_zh}` |
| `execCommandCopy` 抛异常时 textarea 留在 body 里 🟢 | — | `try / finally` |
| README 事实漂移:矩阵 27 → 28 行、`*_throughput_tps`、测试数、中文徽章跳到英文锚点、391 KB 🟢 | — | 已逐条改正;测试数与体积改成不会过期的写法 |

### 精简(删除 / 收口)

- **analyzer**:`Report::prefill_throughput_tps`;`OpCost::bound` 字段 + `finalize` + `with_comm`
  (每个算子算一次却没人读;`cost` 直接接收 `comm_s`);`OpStat.name` 改 `&'static str`
  (来源本就是静态表,省掉逐算子的堆分配);roofline 的 `X_MIN` / `X_MAX` 与 `.min(peak)` 死逻辑;
  `units` 的 5 个换算助手、`comm::all_reduce_s` / `all_gather_s` 降为 `pub(crate)`
  (workspace 内零外部引用);四处上限错误文案统一。
- **web**:`u64_in_range`(只被自己的测试调用)、`lib.rs` 的 `pub use app::App` 与重复的
  `fmt_helpers` 测试、`phase_label` / `bound_zh` 的两份定义、只用了 `is_empty()` 的 `skipped`
  join、无对应样式的 `card-ok`;模块全部私有(web 是 cdylib,没有 rlib 消费者;主机测试下靠
  一个空的 `mount` 桩引用到 `App`)。
- **资源**:CSS 里无引用的 `a` 规则、`.chart-full` / `.chart-main` / `.chart-side`、`.op-table th`
  无效的 sticky;glue.js 的主题 `title` 样式与未被调用的 `window.rfChartPrintMode`;
  `serde` 的 `derive` feature;`.gitignore` 的 `/dist` 与 `crates/web/.gitignore` 的 `target/`
  (没有东西写那里),补上 `__pycache__/`。
- **工具**:`refresh_parity.py` 与 `gen_parity.py` 重复的落盘逻辑合并为 `gen_parity.write_fixtures`;
  `RUST_MODEL` 的裸 `KeyError` 改成带提示的 `SystemExit`。

### 验证

- `cargo fmt --check`、`cargo clippy --workspace --all-targets -D warnings`(host 与 wasm32)零警告;
  117 项测试(analyzer 64 + parity 1 + readme_catalog 4 + web 48);parity 输出行不变。
- 浏览器验收脚本扩到 35 项(原 23 项 + 12 项布局 / 可访问性 / 状态检查:左右缘对齐、
  10 个宽度下读数不溢出且无横向滚动、1000px 下 sticky 不遮挡、焦点环、首屏后无重入动画、
  打印保留配置行、预设选中态、编辑器焦点保留、超容量三处一致等)。
- Python 工具:假 GenZ 解释器验证 dry-run 不落盘、补丁器三种情形(正常 / 同节后续段落不被吞 /
  缺 parity 行必须报错)。

### 同日稍后:两项遗留(parity 重生成、字体许可)

- **parity fixture 重生成为 28 组**(真实 GenZ,源码克隆 `astra-sim/GenZ-LLM-Analyzer@bc2df48`,
  venv 直接从该克隆加载 GenZ):bf16×21、fp8×1、int8×1、int4×4、fp32×1。
  原有 21 组的数值**逐位不变**(fixture 差异为纯新增 7 行),新增的 int8 / int4 / fp32 行与
  Qwen2.5-7B@TP8(ceil 分片)那行全部通过:
  `parity: 28 cases, max rel err ttft=0.0000 tpot=0.0001 weights=0.0000 kv=0.0000`。
- `tools/refresh_parity.py` 的生成段落改进:按显示宽度 80 列折行(CJK 计两列、`code` 与 ASCII 词
  不拆、行首不留收尾标点),与两份 README 的手工折行同风格;中文用顿号、英文用
  "A, B and C";「sub-byte 行进了自动化用例」改为按数据判断;段落末尾指向工具本身。
  dry-run 预览、`--no-verify` 实跑各一遍;补丁器的三个情形(正常 / 同节后续段落不被吞 /
  缺 parity 行必须报错)在临时副本上复验通过。
- README 精度一节:「sub-byte 精度单独覆盖」的措辞更新(fixture 现已含 int4 行,专门的金标准
  测试是额外的全精度钉守);英文 README 里那行中文的 bash 注释改英文;`parity.rs` 头注同步。
- **字体许可**:`crates/web/assets/fonts/` 新增 `OFL-IBM-Plex.txt`、`OFL-Chakra-Petch.txt`,
  取自 `github.com/google/fonts` 的 `ofl/ibmplexsans/OFL.txt` 与 `ofl/chakrapetch/OFL.txt`
  (IBM Plex Sans 与 Mono 的许可文本是同一份),按官方字节原样落盘(sha256 / cmp 核对)。
  五个 woff2 与 Fontsource 官方分发包(`@fontsource/ibm-plex-*`、`@fontsource/chakra-petch`)
  **逐字节相同** —— 是未修改的原件,随附许可即可合规分发(自制子集会触碰保留字体名 "Plex" 的
  OFL §3 限制)。两份 README 的许可节补了字体署名;`index.html` 的 `copy-dir` 让许可文件随
  `dist/fonts/` 一起发布。守卫:`every_bundled_font_ships_its_license`(@font-face 的每个家族
  都要登记许可文件且文本是 OFL 1.1;目录里不许出现无许可家族的 woff2)。

### 未做(留给后续)

- 审查的 Minor 中未处理:CSR 下没有 panic hook(panic 只显示 "Unreachable");数字框越界时
  静默 clamp 且不吸附 step;分析出错时三张图整体消失;`kv_growth::option` 依赖调用方传对
  ctx_len;`validate` 接受次正规正数;`model.rs` 两段分片前导重复;CI(debug wasm 构建可用
  `cargo check` 代替、trunk 未钉版本、`cargo audit` / `concurrency`);没有 `Trunk.toml`;
  release profile 可再加 `codegen-units = 1` / `strip`;Plex Sans 500 只被 tooltip 的粗体用到。

## 2026-12-06 第四轮审查后的变更(报告复核 + 定向修复)

第四轮审查只出报告不改代码;用户选定其中三节实施:「一、已核实的新缺陷(4 条)」、
「二、发布前必须补的(2 条)」、「三、一项结构性改进」。建模公式与 parity 口径连续四轮无问题。

### 一、已核实的缺陷(4 条,全部先写失败测试再修)

- **极小正数规格让报告溢出成 inf**(`analyze.rs`):`validate` 只能穷举输入下界,
  `flops_tflops = 1e-307` 这种正规数就能让 `compute_s` 溢出。输出侧兜底:`Ok` 的报告里所有
  f64 必须有限,否则 `AnalysisError::Overflow { field }`。测试
  `tiny_but_positive_specs_do_not_yield_infinite_report`(1e-307 → ttft_ms;1e-308 → ttft/tpot)。
- **权重自己就超出容量时误报「超过容量于 ctx≈0 token」**(`kv_growth::status`):
  交点是负数。改为先判 `weight_bytes > mem_size_bytes` → 「权重已超出每卡容量」。
  测试 `weights_alone_over_capacity_have_their_own_note`(70B/H100/TP1)。
- **小模型显存显示「0.00 GiB」**(`fmt::gb` 固定单位):删除 `gb`,全部走 `fmt::bytes`
  (按阈值选单位、进位到 1024 时上调一级)。测试 `bytes_have_a_byte_unit_and_carry_at_boundaries`、
  `tps_keeps_two_decimals_below_one`、`tiny_model_memory_is_not_rounded_to_zero`。
  顺带:`tps` 加千分位,0 不再被拆成 "0,.00"。
- **入场动画的 `booted` 定时器从脚本加载起算**(`glue.js`):WASM 下载 / 编译 / 挂载都算在
  700ms 里,慢机器上 `booted` 赶在首屏渲染之前加上,入场动画整段被跳过。改为从**第一张图
  挂载**(`rfChartInit` / `rfChartClear`)起算 900ms。

### 二、发布前必须补的(2 条)

- **ECharts 许可文本入库**:`crates/web/assets/js/echarts-license/{LICENSE,NOTICE,licenses/LICENSE-d3}`
  从 npm `echarts@5.6.0` 包逐字节镜像(cmp 核对),保持包内相对布局 —— LICENSE 附录引用
  `/licenses/LICENSE-d3`(内嵌 d3 的 BSD-3)。`index.html` 本就 `copy-dir` 整目录拷贝
  `assets/js`,许可随构建产物发布。守卫测试 `vendored_echarts_ships_its_license_texts`:
  bundle 里的版本串(`version="5.6.0"`,别认成 zrender 的 `version:"5.6.1"`)、三个许可文件
  的关键内容、`copy-dir` 仍在、两份 README 都写明版本与位置。
  纠正:上一轮报告把 ECharts 版本写成 5.6.1,实际是 **5.6.0**(5.6.1 是 zrender)。
- **子路径部署前提**:新增 `crates/web/Trunk.toml`,只显式钉 `public_url = "/"`
  (`[build] target` 是入口 HTML 而非 rust 三元组,不要写进去);README 部署说明补
  `trunk build --release --public-url /Analyzer/` 与 WASM MIME 的说明。实测:
  `--public-url /Analyzer/` 构建后 CSS/JS/WASM 全部挂在 `/Analyzer/` 下,
  静态服务器上验收 37/37。

### 三、结构性改进:`EChart` 常驻,只做增量更新

- 以前整块内容区是一个 `move || match report.get()` 闭包:组件函数每次改参都重跑 → 新
  `Effect` → 旧 cleanup dispose ECharts → `rfChartUpdate` 找不到实例 → 重新 `init`
  (实测每次改参 `update:3, init:3`,DOM 节点其实都复用了)。
- 现在 `app.rs` 的内容区是静态骨架:横幅 / 配置行 / 指标卡是响应式闭包,三张 `EChart`
  常驻;option 的 Memo 在出错时为 `None`,`EChart` 只 `rfChartClear` 画布并在原位显示
  「参数无效,暂无图表」(`.chart-wrap` + `.chart-empty`),恢复后同一实例接着 `setOption`。
  验收:改参 30 次 **0 次 init / 0 次 dispose**;Ok/Err 来回 6 次实例不销毁。
- 顺手关掉上轮「未做」里的「分析出错时三张图整体消失」:出错态面板保留、读数显示「—」、
  容量标签不渲染(没有报告就没有「容量内」可说)、复制按钮与明细表隐藏。
- `CopyButton` 组件:摘要文本在点击时才拼(`report.with_untracked`),不再每次改参都拼。
- 打印:高度规则从 `.chart` 移到 `.chart-wrap`(300px,三图等高),仍是一页。

### 验证

fmt;clippy host + wasm32 零警告;120 项测试(analyzer 65 + parity 1 + catalog 4,web 50);
浏览器验收 **37/37**(新增 `[9c]` 出错态、`[10m]` booted 定时器从首张图挂载起算;
`[9a]`/`[9b]` 改为断言 0 次 init / dispose),根路径与 `/Analyzer/` 子路径各跑一遍;
`[10m]` 做过突变验证(把 `scheduleBoot()` 挪回脚本加载处 → FAIL)。截图复核默认态、
出错态、打印 PDF(一页)。验收脚本第三个参数为子路径 base。

### 未做(留给后续)

- 上轮「未做」里仍未动:panic hook;数字框越界 clamp;`validate` 接受次正规正数;
  `model.rs` 重复段;CI 的若干建议;release profile;Plex Sans 500。
- `kv_growth::option` 依赖调用方传对 ctx_len:`app.rs` 里已收口为一个 `ctx_len: Memo<u64>`
  供 KV option / status 共用,但函数签名本身没变。

### 同日稍后:去掉顶栏与 README 的仓库链接

用户要求去掉标题栏右侧的「AtomGit」链接,以及两份 README 徽章栏里的同一链接。
`.topbar-inner` 从三列 grid(品牌 / 下拉 / 链接)改为两列,下拉组右缘直接对齐内容区右缘;
删除 `.gh-link` 样式(含打印时的隐藏规则);中屏断点的两行布局改为「品牌 / 下拉」。
验收 `[10g]` 改为量 `.topbar` 右缘并断言顶栏无链接;README 首页截图重拍(尺寸不变,2800×2452)。

## 2026-12-07 第五轮审查 + 界面美化(仪器面板精修)

用户要求「重新 review 一下当前的代码,美化一下主界面」。审查走三路并行只读代理
(analyzer / web Rust / 资源与工具链),界面美化按 [设计文档](2026-12-07-ui-instrument-polish-design.md)
逐节确认后实施。分支 `ui/instrument-polish`。

### 一、审查结论与修掉的缺陷

公式层与 parity 口径第五次复核依然干净(28 组逐值、u64 加法层、40 万组极值 fuzz 零 panic)。
这一轮真正的问题集中在**输出侧兜底**、**web 层的 u64 累加**与**许可合规**:

| 级别 | 位置 | 问题 | 修法 |
|---|---|---|---|
| Critical | `LICENSE-GenZ`(新) | `crates/analyzer` 是 GenZ(MIT)的移植,仓库没有保留上游版权与许可声明 | 逐字拷贝上游 LICENSE;`index.html` 用 `rel="copy-file"` 带进 dist;两份 README 指向它;守卫测试 |
| Critical | `app.rs` 明细表 tfoot | 相位小计 `.sum::<u64>()`:较大自定义模型 + 满 batch 时 prefill 相位 ≈2.3e19 > u64::MAX,release 回绕成小 5 倍的数、debug panic | `PhaseTotal` 按 f64 累加;`fmt::bytes_short` 收 f64;回归测试 |
| Important | `analyze.rs` 有限性守卫 | 检查做在换算前的秒上,`×1000` 溢出没人管:`eff_compute=1e-307` / `flops=1e-303` 返回 `ttft_ms = inf` 的 `Ok`(旧测试只测 1e-307 / 1e-308 两档) | 先构造 `Report` 再检查 `ttft_ms / tpot_ms / decode_throughput_tps`;补 `1e-303` 档的回归 |
| Important | `app.rs` 明细表副标题 | 写死「按耗时降序」,点列头后文案是错的;默认排序态没有体现在 `aria-sort` | 副标题跟排序态走;初值 `Some((耗时, 降序))` |
| Important | `style.css` 打印 | `.mem-legend` / `.banner.error` / `.th-sort.sorted` 在白底上是深色主题的浅色(2.9–3.5:1) | 打印改为覆盖 `:root` 令牌,所有规则自动换墨色 |
| Important | `style.css` 折叠开关 | 桌面端 `.fold-toggle` 可聚焦、无焦点环、按了没反应(WCAG 2.4.7) | `@media (min-width: 901px) { display: none }` |
| Important | README ×2 | 六处「每次按键重算」与代码不符(数字框是 change 提交);「no buttons」与同列两个按钮矛盾 | 改为「每次改动重算(数字框失焦 / 回车提交)」 |
| Minor | `readme_catalog.rs` 系统表 | 子串匹配:`"1600 GiB/s".contains("600 GiB/s")` 为真 | 单元格比较,允许以非字母数字隔开的前后缀 |
| Minor | `nice_max` | 0.2 的下限让极小量程的柱子不可见 | 去掉下限;非正 / NaN 返回 1 |
| Minor | 对数滑块 | 1000 个位置下 batch 高端 12 个整数取不到 | `SLIDER_POS` 10000;穷举测试 |
| Minor | `glue.js` | `applyDefaults` 对原始值 base 抛 TypeError;`kvCurTip` 缺判空;ECharts 自动 aria 覆盖手写 `aria-label`;`rfChartResize` 无实例也返回 true | 四处补齐 |
| Minor | `editors.rs` | 清 custom 与设 key 的顺序有「哨兵查静态表」的中间态 | 先设 key 再清 custom |
| Minor | `analyze.rs` | `mem_size_bytes` 截断且 `as u64` 饱和到哨兵值;`Overflow` 文案写「超出 u64 范围」;层数上限的 reason 不带数字;`debug_assert` 查错字段 | 四处补齐 |
| Minor | `tools/gen_parity.py` | 先写 parity.json 再做名字映射校验,失败留半成品;无 `encoding` | 两份内容先生成完再一起落盘 |

### 二、界面:仪器面板精修

- 全页只有读数条是一块带框的面(四格、发丝线分隔、数字 2.2rem 单位缩小、吞吐格强调色 +
  格顶短线);图表段落与侧栏小节去掉盒子,改为「标题 + 主线 + 内容」,画布透明、蓝图网格透出。
- 字体分工:Chakra Petch 只做品牌与段落标题,标签走 Plex Sans(去掉全大写 + 字距),数字走 Plex Mono。
  Chakra Petch 的数字是比例宽的(实测 1111 vs 8888 差 68%),不能做读数。
- 顶栏 76 → 61px:品牌加屋顶折线 SVG 标记,下拉标签行内;≤640px 标签回到控件上方
  (行内会把「精度」挤成一个字母),七列网格让 bf16 在 320px 也放得下。
- Roofline 轴量程贴数据:下界只垫 0.15 格、上界直接对数据取 1-2-5(以前两端各空一格);
  屋顶线颜色走新的 `theme:roof` 令牌(深色 `#9aa4b6` / 打印 `#6b7280`)。
- 预设网格:平板四列、手机两列;`--topbar-h` 按实测校准(61px / 103px)。

### 验证

fmt 干净;clippy host + wasm32 零警告;**139 项测试**(analyzer 67 + parity 1 + catalog 4,web 67);
浏览器验收原 **37/37**(`[5g]` 的「打印布局」代理改为直接断言语义,`[10h]` 的顺序按 IA 重排后修正)
+ 新增 **18/18**(读数条结构 / 字体分工 / 对比度 ≥ 4.5:1 / 十个宽度下拉不截断 / 顶栏校准 /
折叠开关 / 预设列数 / 排序文案与 aria / ECharts aria / Roofline 量程 / OOM 红边 / 打印令牌 /
出错态);canvas 标签无重叠;`refresh_parity.py --dry-run` 真跑 GenZ 28 组、README 无变化;
README 首页截图重拍。

### 未做(留给后续)

- 审查提到但没动:sub-byte 精度下 `Tensors::total_bytes` 的饱和哨兵失效(需要 heads≈3e18,仅库使用者)、
  `bytes < offchip_bytes` 倒挂与 Int2 极小模型算子从 roofline 消失(Genz 口径问题)、编辑器红框不随值复位、
  KV 头数校验只在 KV 字段下显示、parity 矩阵缺 Df/V 的 ceil 分片与 out=0 行、CI 的若干建议。
- 仓库 origin 仍指 AtomGit,远端已提示迁往 GitCode。

## 2026-12-07 混合注意力建模(GDN + 全注意力)与 Qwen3.8-27B

用户「分析 qwen3.8 27B 模型,增加该模型」。官方 `config.json` 表明它是混合注意力
(48 层 Gated DeltaNet + 16 层带输出门的全注意力),按普通 GQA 近似会把 KV 高估 4 倍、
在长上下文下误报 OOM。用户选择真实建模,设计文档
`docs/plans/2026-12-07-hybrid-attention-gdn-design.md`。分支 `feat/hybrid-attention`。

- analyzer:`ModelConfig.hybrid`(`HybridAttn` / `LinearAttn`)、`Op::Gdn`、`Tensors.s`(状态读 + 写,
  恒在片外)、`Op::state_bytes`;`Report.state_bytes` / `state_bytes_per_seq`;
  `total_bytes = 权重 + 状态 + KV`;KV 只算全注意力层;`validate` 查混合字段。
- 模型表加 `Qwen/Qwen3.8-27B`(26,893,352,960 参数、64 KiB KV/token、146.8 MiB 状态/序列)。
- 算子生成重构成 `Shards` 共享前导(两个相位不再各写一遍分片代码)。
- UI:显存格三段(权重 | 状态 | KV)+ 每序列状态一行;KV 图基线含状态(图例「权重+状态」「总需求」);
  模型概要多「层排布」「状态 / 序列」;摘要多「状态」段;预设加「Qwen3.8 27B」「Qwen3.8 32K」;
  自定义编辑器提示混合参数不可编辑。
- README(两份):目录表 11 行、预设 10 个、建模假设加 4 行、明确「无 GenZ parity」。
- 验证:workspace 测试 157 项通过(原 28 组 parity 不动);fmt / clippy(host + wasm32)零警告;
  浏览器验收:混合模型 32/32(根路径与 `/Analyzer/` 子路径)、原有 37 + 18 项不回归。

## 2026-12-07 Qwen4-35B-A3B:MoE + 稀疏注意力 + 门控残差 + n-gram 表

用户「继续增加qwen4 35B」。查到是 `Qwen/Qwen4-35B-A3B`(`model_type qwen4_moe`,35B 总 / 3B 激活,
另加 20B n-gram 嵌入与 2B MTP):40 层 = 30 GDN + 10 稀疏注意力;每层 FFN 是 256 专家 top-8 + 1 共享;
QSA 预算 2048 token、indexer 4 查询头 / 1 键头 × 128、压缩比 4;门控残差 4 分支 × 秩 256;第 1 层 PLE。
用户选「完整建模」+「两个 bf16 单卡预设」。设计文档 `docs/plans/2026-12-07-qwen4-moe-design.md`,
分支 `feat/qwen4-moe`(基于 `feat/hybrid-attention`)。

- analyzer:`ModelConfig.{moe, sparse_attn, residual, ple, host_weight_elems}`;`Op::Experts`(常驻全部专家,
  一步只读命中的 `E·(1 − (1 − k/E)^(batch·n))` 个);`OpCategory::Residual`;KV cache 改闭式(含 indexer 键);
  `Report.active_weight_bytes / host_weight_bytes`;`Op::weight_read_elems`;`validate` 校验新字段。
- 算子生成进一步收成 `push_block_head / push_attention / push_block_tail / push_ffn / push_hc` 五个共享片段。
- 模型表加 `Qwen/Qwen4-35B-A3B`(35,033,268,224 参数、20.62 KiB KV/token、61.41 MiB 状态/序列、主机 20.48B)。
- UI:概要加「专家 / 激活权重 / token / 稀疏注意力 / 主机内存」;分解图类别 Residual、图例只列出现的类别;
  预设「Qwen4 35B」「Qwen4 35B 32K」(共 12);自定义编辑器提示全部继承项。
- README(两份):目录 12 行、预设 12 个、建模假设加 3 行(MoE 路由 / 稀疏注意力 / 门控残差与 n-gram 表)、体积 ≈500 KB。
- 验证:workspace 测试 171 项(parity 28 组不动);clippy host + wasm32 零警告;浏览器验收 Qwen4 24/24、
  混合 32/32、原有 37 + 18 项不回归(根路径与 `/Analyzer/` 的 release 构建各一遍)。

## 2026-12-07 GLM-5.3:MLA + DSA(跨层共享 indexer)+ 前 3 层稠密的 MoE

用户「继续增加Zai/GLM5.3 模型」。查到是 `zai-org/GLM-5.3`(`model_type glm_moe_dsa`,FP8 块量化 checkpoint,
官方口径 744B 总 / 40B 激活):78 层全是 MLA(H 64、Q 秩 2048、KV 秩 512 + 64 RoPE、192 / 256 维)+ DSA
(lightning indexer 32 头 × 128、top-2048、每 4 层选一次 top-k → 21 层自带 indexer、57 层复用);
`first_k_dense_replace 3`:前 3 层稠密 FFN(12288),后 75 层 MoE(256 专家 top-8 + 1 共享,中间维 2048)。
按 safetensors 形状逐项求和 = 743,375,831,040,加归一化与 MTP 层(约 9.95B)恰好等于 checkpoint 全部张量。
用户选「完整建模」+「两个 fp8 8 卡预设」。设计文档 `docs/plans/2026-12-07-glm53-mla-dsa-design.md`
(§7.1 公开实测锚点取自 SGLang cookbook,§8 实施偏差),分支 `feat/glm53-mla-dsa`(基于 `main`)。

- analyzer:`ModelConfig.mla`(`MlaAttn`:两个相位都按权重吸收形态计)、`MoeConfig.{shared_expert_gate, dense_layers}`、
  `Indexer.{share_every, skip_offset}`;新算子 `QKV down / Q up / KV up / Indexer q`;`Logit` 的 d = KV 秩 + RoPE、
  `Attend` 的 d = KV 秩并以 `w_on` 复用 `Logit` 刚读入的潜在向量(新驻留态 `PREFILL_ATTEND_KV_ONCHIP` /
  `DECODE_KV_ONCHIP`);`Op::kv_elems` 改为只计片外读到的 KV;KV 闭式按「每层 576 + 21 层 indexer 键」,
  **TP 下每卡复制不缩小**;`validate` 查 MLA 各维、稠密层数、indexer 共享频率,并拒绝 MLA + 混合注意力。
- 模型表加 `zai-org/GLM-5.3`(743,375,831,040 参数、40,297,758,720 激活、93 KiB KV/token bf16)。
- UI:概要加「注意力 MLA 秩 2048/512」与「indexer 层 21 / 78」(文案实测折行后改短);预设「GLM-5.3 8卡」
  「GLM-5.3 32K」(8×GH200 · fp8 · TP 8,共 14);自定义编辑器提示 MLA 与稠密首层。
- README(两份):目录 13 行、脚注 ⁵、预设 14 个、建模假设加 2 行(MLA / DSA indexer 与稠密首层);
  顺手改正「不建模 MoE」与 roadmap。
- 验证:workspace 测试 187 项(parity 28 组不动);clippy host + wasm32 零警告;浏览器验收 GLM 32/32
  (根路径与 `/Analyzer/`),Qwen4 24 / 混合 32 / 原有 37 + 18 项不回归。
- 分析结论(8×GH200 fp8 TP8):8K/1K、batch 1 → TTFT 87.2 ms、TPOT 4.24 ms、236 tok/s、88.23 GiB;
  32K → TPOT 4.25 ms(几乎不涨),256K → 5.05 s 里 indexer 占 59%;batch 128 → 4,921 tok/s;
  对照 SGLang cookbook(8×H200 FP8 + MTP)每步快 1.9–2.0×,roofline 是上界。

## 2026-12-08 GLM-5.3-Flash:KDA + NoPE-MLA/DSA 混合排布 + 键池 indexer + mHC 残差

用户「继续增加Zai/GLM5.3-flash 模型」。查到是 `zai-org/GLM-5.3-Flash`(`model_type glm5_next`,FP8 块量化 checkpoint,
官方口径 320B 总 / 18B 激活;其中 MTP 草稿层 7.4B、视觉塔 0.56B 不计 → 文本模型 313.3B):45 层按 3 : 1 排列 ——
34 层 KDA(Kimi Delta Attention:逐通道门控的 delta 规则,门控走秩 128 的低秩投影)+ 11 层 MLA(`qk_rope_head_dim 0`,
NoPE;Q 秩 1536、KV 秩 512、nope / v 各 256、64 头)带 DSA(indexer 32 头 × 128、top-2048、键池压缩 4、每层自带);
前 3 层稠密 FFN(12288),后 42 层 MoE(288 专家 top-8 + 1 共享,中间维 2048);mHC 4 条残差流
(注意力块与 MLP 块各一个 `fn [24,16384]` 投影)。按 safetensors 形状逐项求和 = 313,322,766,336,
与 checkpoint 文本模型只差 0.007%(FP8 块 scale、卷积核与小向量)。
用户选「完整建模」+「H100 8 卡一对」。设计文档 `docs/plans/2026-12-08-glm53-flash-design.md`
(§7.1 公开实测锚点、§7.2 分析结论、§8 实施偏差),分支 `feat/glm53-flash`(基于 `feat/glm53-mla-dsa`)。

- analyzer:`ModelConfig.mhc`(`ManifoldHyperConnections`,与门控残差互斥);`LinearAttn.gate_rank`
  (> 0 = KDA:`GDN in` 少一份整份输出门、多一个 `GDN gate`);`Indexer.kpool`(键 + 池化门各 dim 维 / token,
  `Indexer` 算子按池读入);`MlaAttn.qk_rope_dim` 允许为 0;MLA 可以进混合排布(全注意力层 `LayerShape::Mla`、
  线性层 `LayerShape::Gdn`);新算子 `HC attn` / `HC ffn`(类别 Residual、每卡复制)与 `GDN gate`;
  `Op::Attn.kv_dim`(每个键读入的缓存元素数,通常 = d)。
- 模型表加 `zai-org/GLM-5.3-Flash`(313,322,766,336 参数、16,738,287,616 激活、16.5 KiB KV/token bf16、
  140.8 MiB 状态/序列 bf16)。
- UI:概要的「注意力」title 写明 NoPE、「层排布」title 写明 KDA、「稀疏注意力」title 补键池,新增「残差 mHC 4 流」;
  预设「GLM-Flash 8卡」「GLM-Flash 32K」(8×H100 · fp8 · TP 8,共 16);自定义编辑器提示 KDA / NoPE / 键池 / mHC。
- README(两份):目录 14 行、脚注 ⁶、预设 16 个、建模假设加 3 行(KDA / NoPE MLA 与键池 indexer / mHC);
  Qwen4 行的 KV 改成 20.6 KiB(目录守卫改为一位小数)。
- 验证:workspace 测试 197 项(parity 28 组不动);clippy host + wasm32 零警告;浏览器验收新增 Flash 46/46
  (根路径与 `/Analyzer/`),GLM 32 / Qwen4 24 / 混合 32 / 原有 37 + 18 项不回归。
- 分析结论(8×H100 fp8 TP8):8K/1K、batch 1 → TTFT 50.2 ms、TPOT 2.39 ms、418 tok/s、36.81 GiB;
  decode 里通信 72%(90 次 AR),prefill 里路由专家 33%、通信 30%、mHC 6.6%;256K → TPOT 2.59 ms
  (indexer 占 prefill 39%);batch 256 → 13,633 tok/s;bf16 TP 8 刚好放下(73.43 GiB);
  对照 SGLang cookbook(8×H100 TP8/EP8 + MTP)每步 13.1 ms,是本工具的 5.5 倍。

## 2026-12-08 DeepSeek-V4.1-Flash:CED 编码器-解码器 + CSA2 压缩稀疏注意力 + 分层 indexer + Engram + mHC + 钉死的格式

用户「继续增加deepseek-4.1-flash 模型」。查到是 `deepseek-ai/DeepSeek-V4.1-Flash`(`model_type deepseek_v41`,官方口径
552B backbone + 196B Engram memory、8B prefill / 16B decode 激活):40 层因果编码器-解码器(前 20 层编码器、后 20 层解码器,
prefill 只跑编码器,解码器只重放最后 128 个 token);每层是没有 `kv_b` 的 MLA(Q 秩 1280、KV 秩 512、64 头 × 512,RoPE 在潜向量
末 64 维)+ 分组低秩输出投影(8 组 × 1024);CSA2:注意力读 128 token 滑动窗口 + 512 条压缩条目,压缩 KV 与 indexer 键只在
第 2 / 8 / 14 / 20 层生成、40 层共享(编码器压缩比 2、解码器 1),indexer 在 8 层运行、Reindex 层只在 16,384 个候选位置里打分
→ 全局 KV 每 token 1,600 个元素;全部 40 层 MoE(384 专家 top-6 + 1 共享,中间维 2304)+ mHC 4 流;Engram 在第 1 / 14 层
(196.6B 条目的 FP8 哈希表,查 6144 条 / token,`wkv [25600, 6144]` 每卡复制)。按 safetensors 形状逐项求和 = 551,880,228,864,
加两张表 = 748,494,078,464,与 checkpoint 文本模型只差 606,320(归一化 / 路由偏置)。
**混合精度**:路由专家是 MXFP4(QAT 训练出来的格式)、主 KV 是 FP4 + 每 16 个元素 1 B 缩放、indexer 键 MXFP4 → 890 B/token
(与论文一致),不随所选精度变。用户选「完整建模」+「8×H100 一对预设」+「Engram 表放主机内存」。设计文档
`docs/plans/2026-12-08-deepseek-v41-flash-design.md`(§7.1 公开实测锚点、§7.2 分析结论、§8 实施偏差),分支 `feat/dsv41-flash`(基于 `main`)。

- analyzer:`units.rs` 新增 `Format { bits, scale_block }`(有理数字节比:fp4 + 32 → 17/32、fp4 + 16 → 9/16)与
  `Formats { dense, experts, kv }`;`Op::offchip_bytes_with / total_bytes_with`、`roofline::cost_with`(只有 `Experts` 的算力按
  专家格式折算,`Attn` 的算力跟所选精度),旧签名是三个角色同一精度的薄封装 → parity 28 组与现有 15 个模型逐位不变。
  数据模型:`MlaAttn { kv_up, out_rank, out_groups }`、`SparseAttn { window, csa2 }`、`Csa2`、`CausalEncoderDecoder`、
  `EngramConfig`、`MoeConfig.expert_format`、`Indexer.key_format`、`ModelConfig::formats(bits)` 是格式唯一真源。
  新算子:`Compress`、`Indexer k`、`Indexer q`、`OutProj a`(每组一个 GEMM)/ `OutProj b`、`Engram AR`、`Engram wkv`;
  滑动窗口环形缓存按状态计(不随上下文增长);KV 闭式按 KV 源层 × 压缩比。`validate` 查分组输出 / TP、csa2 层表与候选池、
  ced、engram 字段。
- 模型表加 `deepseek-ai/DeepSeek-V4.1-Flash`(551,880,228,864 参数、16,129,982,464 激活、890 B KV/token、1.41 MiB 状态 / 序列、
  主机 202,758,032,400 B)。
- UI:概要加「层排布 编码 20 / 解码 20」「主机内存 188.83 GiB」「indexer 层 8 / 40」,稀疏注意力「128 窗 + 512 条」,
  KV / 专家 的 title 注明钉死的 checkpoint 格式;摘要新增「格式」行、「主机」行按模型写表名;预设「DS-V4.1 8卡」
  「DS-V4.1 32K」(8×H100 · fp8 · TP 8,共 18);自定义编辑器提示 CED / CSA2 / 分组低秩 / Engram / 钉死的格式。
- README(两份):目录 15 行、脚注 ⁷、预设 18 个、精度一节说明钉死的格式、建模假设加 5 行(CED / 没有 kv_b 的 MLA /
  CSA2 + 分层 indexer / 钉死的格式 / Engram);目录守卫对 KV 不足 1 KiB 的模型按字节写(890 B)。
- 验证:workspace 测试 213 项(parity 28 组不动);clippy host + wasm32 零警告;release WASM 518,195 B(+3.6%);
  浏览器验收新增 V4.1 47/47(根路径与 `/Analyzer/`),Flash 46 / GLM 32 / Qwen4 24 / 混合 32 / 原有 37 + 18 项不回归。
- 分析结论(8×H100 fp8 TP8):8K/1K、batch 1 → TTFT 34.9 ms、TPOT 2.20 ms、455 tok/s、35.30 GiB(主机 188.83 GiB);
  decode 里通信 69%(80 次 AR),prefill 里路由专家 34.5%(MXFP4 40.9 GiB)、通信 22%;32K → TPOT 2.20 ms(几乎不涨),
  256K → TTFT 1.18 s 里 indexer 36%;batch 256 → 18,716 tok/s;bf16 → TPOT 2.67 ms、36.96 GiB(专家与 KV 不翻倍);
  TP 4 放得下(69.78 GiB)、TP 2 放不下;对照 SGLang 8×H200 1P1D 的 TPOT 2.27–3.17 ms(含 DSpark)同一量级。

## 2026-12-08 upstream(rust_genz / LLM-Analyzer)分析与两套核心交叉验证

用户把 `https://github.com/zhangzhaoju/rust_genz.git` 设为 `upstream` 并要求「分析一下 upstream 的代码,看一下如何进行合并」。
查到它是一条**独立历史**(5 个提交,与本仓库没有共同祖先):整份 GenZ 的 Rust 替代 —— `crates/genz-core` 内核 + `genz` CLI
(JSON API)+ PyO3 + 与原包同路径的 Python 兼容层 + Streamlit + 15 个 notebook + ASTRA / SCALE-Sim / AIConfigurator / CUDA 适配器,
88 个模型 / 13 款硬件(GenZ 原生的 MHA / GQA / SWA / MoE / Mamba),长处是 PD 分离 / MTP / DP·CP·EP·PP 分组 / 并行搜索;
没有本仓库的 MLA / GDN / 稀疏注意力 / CED 等新架构。试合并(`--allow-unrelated-histories`,临时 worktree)只有 5 个根文件冲突,
合并后 241 项测试全过、clippy 零警告、web 用 `web-release` profile 保持 524 KB。用户选「先做两核交叉验证」。

- 交叉验证:upstream 的 `genz` CLI 对 GenZ parity 的 28 组 → TTFT 一致到 1e-7、TPOT 最大差 0.0098%(全部来自 GenZ 把 decode 的
  lm_head 当 ALL_OFF 的约定)、权重(untied)与 KV 逐值相同;随机 240 组(修正后)TTFT 一致、TPOT ≤ 0.059%、权重 / KV 相同
  (除 `output = 0` 的 +1 token 边角);upstream 对超容量的 46 组按 GenZ 行为报错而本仓库标 OOM 继续算。
- **修掉一个错**:`Qwen/Qwen2.5-32B` 头数 64 → 官方的 40(参数量 34.8B → 32.8B,TTFT 偏高 1.4–27.5%、TPOT 2.2–6.3%);
  新增单测钉住官方配置;README 目录行改 32.8 B / 40 / 8。GenZ parity 矩阵不含这个模型,所以之前没测出来。
- 报告与合并方案(A 单仓共存 / B 统一核心 / C 保持两仓 + 交叉验证工具)在 `docs/plans/2026-12-08-upstream-crosscheck.md`;
  合并方式待用户决定,仓库结构没动。

## 2026-12-08 合入 upstream(LLM-Analyzer),以 Web 应用为主

用户「以我们这个界面为主,合入 upstream 的代码」,并选了「保留 upstream 的目录」+「先合 fix 再合并」:
`main` 先快进到 `fix/qwen25-32b-heads`(38c97a3),再在分支 `feat/merge-upstream` 上
`git merge --allow-unrelated-histories upstream/main`(055be8f,父 = 38c97a3 + 043cfa0)。**未合并到 main、未推送。**

- 冲突只有 5 个根文件:`Cargo.toml` 成了「`llm-analyzer` 包 + workspace(members 加 `crates/analyzer`、`crates/web`)」,
  保留 `[workspace.package]`;`[profile.release]` 归命令行版(overflow-checks),新增 `[profile.web-release]`
  (z + lto)给浏览器版;`Cargo.lock` 以 upstream 的为底只追加我们的依赖(211 个包);`LICENSE` / `README.md` 以我们为主,
  upstream 的 README 另存 `docs/llm-analyzer.md`;`.gitignore` 合并。
- `Trunk.toml` 指定 `cargo_profile = "web-release"`,命令不变、wasm 仍 518,195 B(默认 release 会到 696 KB)。
- CI 加 `genz` CLI 冒烟(GPT-2 prefill 128 @A100 = 0.231904209 ms);两份 README 加「一个仓库里的两套分析器」。
- 验证:fmt / clippy(host + wasm32)零警告,`cargo test --workspace` 242 项,release wasm 根路径与 `/Analyzer/` 各 518,195 B,
  Playwright 47 ×2 + 46 / 32 / 24 / 32 / 37 / 18 不回归,CLI 冒烟通过;Python 兼容层 / Streamlit / wheel 本机没有 pandas,未实测。
