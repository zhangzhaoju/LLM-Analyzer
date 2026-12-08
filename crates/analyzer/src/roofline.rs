use crate::npu::NpuSpec;
use crate::ops::{Op, Residency};
use crate::units::{bw_gib_to_bytes, tflops_to_ops_per_sec, Bits, Formats};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Compute,
    Memory,
    Comm,
}

impl Bound {
    /// 受限类型的英文短名(中文文案由 UI 层自己映射)
    pub fn label(self) -> &'static str {
        match self {
            Bound::Compute => "Compute",
            Bound::Memory => "Memory",
            Bound::Comm => "Comm",
        }
    }
}

/// GenZ 的受限类型判定规则(单一真源)。
///
/// com_to_mem_ratio = compute/memory;>1 → Compute,否则 Memory;
/// compute==memory==0 且 comm>0 → Comm;memory==0 时 ratio 记 0。
///
/// 单算子与聚合口径(把同相位同名算子的累计时间喂进来)都走这一个函数。
pub fn derive_bound(compute_s: f64, memory_s: f64, comm_s: f64) -> Bound {
    if memory_s == 0.0 && compute_s == 0.0 && comm_s > 0.0 {
        Bound::Comm
    } else {
        let ratio = if memory_s > 0.0 {
            compute_s / memory_s
        } else {
            0.0
        };
        if ratio > 1.0 {
            Bound::Compute
        } else {
            Bound::Memory
        }
    }
}

pub struct OpCost {
    pub compute_s: f64,
    pub memory_s: f64,
    /// 集合通信时间:由调用方经 `comm::sync_time_s` 求出传入,非 Sync 算子为 0
    pub comm_s: f64,
    /// 三者取大;受限类型不在这里推导,需要时用 [`derive_bound`]
    pub exec_s: f64,
}

/// GenZ operator_base.py::get_roofline 语义的逐算子计时代价。
/// exec_s = max(compute, memory, comm)。
///
/// 全部张量按精度 `bits` 计(三个角色同一精度的薄封装,见 [`cost_with`])。
pub fn cost(op: &Op, sys: &NpuSpec, bits: Bits, batch: u64, comm_s: f64) -> OpCost {
    cost_with(op, sys, &Formats::uniform(bits), batch, comm_s)
}

/// [`cost`] 的按角色版本:路由专家(`Op::Experts`)的权重字节与算力折算用 `Formats::experts`,
/// KV cache(`Op::Attn` 的 w)用 `Formats::kv`,其余用 `Formats::dense`。
pub fn cost_with(op: &Op, sys: &NpuSpec, f: &Formats, batch: u64, comm_s: f64) -> OpCost {
    // compute = MACs × compute_multiplier / (峰值 MAC/s) / eff_compute。
    // 只有路由专家按自己的格式折算算力(FP4 矩阵乘);注意力的 KV 哪怕存成 FP4,核心仍是反量化后在
    // 激活精度上算(论文 §2.4.4),所以 `Attn` 的算力跟 `dense`、只有字节跟 `kv`。
    let mult = op.compute_format(f).compute_multiplier();
    let compute_s =
        op.macs(batch) as f64 * mult / tflops_to_ops_per_sec(sys.flops_tflops) / sys.eff_compute;

    // memory:逐张量按 Residency 选片上/片外带宽
    let memory_s = if op.macs(batch) == 0 {
        // GenZ 特例:MACs==0(Sync)不产生访存计时
        0.0
    } else {
        tensor_time(op, sys, f, batch) / sys.eff_mem
    };

    OpCost {
        compute_s,
        memory_s,
        comm_s,
        exec_s: compute_s.max(memory_s).max(comm_s),
    }
}

/// 逐张量(a/w/o)按驻留选带宽的访存时间;状态流量(`Tensors::s`)恒走片外带宽。
/// w 按角色取格式(见 [`Op::weight_format`]),a / o 按 `Formats::dense`。
fn tensor_time(op: &Op, sys: &NpuSpec, f: &Formats, batch: u64) -> f64 {
    let res = match op {
        Op::Gemm { res, .. }
        | Op::Attn { res, .. }
        | Op::Gdn { res, .. }
        | Op::Experts { res, .. } => *res,
        // 仅防御;cost() 的 MACs==0 守卫先返回
        Op::Sync { .. } => Residency::ALL_OFF,
    };
    let t = op.tensors(batch);
    let on = bw_gib_to_bytes(sys.onchip_bw_gib);
    let off = bw_gib_to_bytes(sys.mem_bw_gib);
    let per = |bytes: u64, on_chip: bool| bytes as f64 / if on_chip { on } else { off };
    per(f.dense.mem_bytes(t.a), res.a_on)
        + per(op.weight_format(f).mem_bytes(t.w), res.w_on)
        + per(f.dense.mem_bytes(t.o), res.o_on)
        + t.s as f64 / off
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::systems;
    use crate::ops::{Collective, OpCategory, Residency};
    use crate::units::{Format, Formats};

    fn h100() -> NpuSpec {
        systems::get("H100_GPU").unwrap()
    }

    fn qkv_prefill() -> Op {
        Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        }
    }

    #[test]
    fn qkv_prefill_h100_bf16() {
        // python3 金标准:
        // compute = 6144*2048*4096 / (989e12/2)        = 1.0422569777957533e-4
        // memory  = (2048*4096+6144*4096+2048*6144)*2 / (3400*2^30)
        //                                                = 2.5275735294117647e-5
        let c = cost(&qkv_prefill(), &h100(), Bits::Bf16, 1, 0.0);
        let compute = 1.0422569777957533e-4;
        let memory = 2.5275735294117647e-5;
        assert!((c.compute_s - compute).abs() < compute * 1e-6);
        assert!((c.memory_s - memory).abs() < memory * 1e-6);
        assert!((c.exec_s - compute).abs() < compute * 1e-6);
        assert_eq!(
            derive_bound(c.compute_s, c.memory_s, c.comm_s),
            Bound::Compute
        );
    }

    #[test]
    fn decode_gemv_is_memory_bound() {
        // m=6144, n=1, k=4096, DECODE: a、o 走片上 18000 GiB/s,w 走片外 3400 GiB/s
        // compute = 6144*4096/(989e12/2) = 5.089145399393327e-8
        // memory  = 6144*4096*2/(3400*2^30) + (4096+6144)*2/(18000*2^30)
        //         = 1.3787824344011694e-05
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 1,
            k: 4096,
            res: Residency::DECODE,
            cat: OpCategory::QKVO,
        };
        let c = cost(&op, &h100(), Bits::Bf16, 1, 0.0);
        assert!((c.compute_s - 5.089145399393327e-8).abs() < 5.089145399393327e-8 * 1e-6);
        assert!((c.memory_s - 1.3787824344011694e-05).abs() < 1.3787824344011694e-05 * 1e-6);
        assert_eq!(
            derive_bound(c.compute_s, c.memory_s, c.comm_s),
            Bound::Memory
        );
    }

    #[test]
    fn zero_macs_zeroes_memory() {
        // GenZ 特例:MACs==0(Sync)→ memory_s 强制 0
        let op = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 2048 * 4096,
            nodes: 8,
        };
        let c = cost(&op, &h100(), Bits::Bf16, 1, 0.0);
        assert_eq!(c.memory_s, 0.0);
        assert_eq!(c.compute_s, 0.0);
    }

    /// GDN 核心 decode(Qwen3.8-27B 每层):状态读 + 写 6 MiB 走片外带宽,
    /// 计算只有 2.4 M MAC —— 访存受限,状态流量不随精度缩放。
    #[test]
    fn gdn_decode_core_is_state_bandwidth_bound() {
        let op = Op::Gdn {
            name: "GDN core",
            hv: 48,
            dk: 128,
            dv: 128,
            m: 1,
            chunk: 64,
            conv_channels: 10_240,
            conv_kernel: 4,
            state_elem_bytes: 4,
            res: Residency::DECODE,
        };
        let sys = h100();
        let c = cost(&op, &sys, Bits::Bf16, 1, 0.0);
        // memory = 6,291,456 B / 3400 GiB/s + (a + o)·2 B / 18000 GiB/s
        let state_s = 6_291_456.0 / bw_gib_to_bytes(sys.mem_bw_gib);
        let act = ((10_240 * 4 + 48 * 128) + 48 * 128) as f64 * 2.0;
        let memory = state_s + act / bw_gib_to_bytes(sys.onchip_bw_gib);
        assert!((c.memory_s - memory).abs() < memory * 1e-9);
        assert!(c.compute_s * 100.0 < c.memory_s, "compute={}", c.compute_s);
        assert_eq!(
            derive_bound(c.compute_s, c.memory_s, c.comm_s),
            Bound::Memory
        );
        // int4 模型:状态仍是 fp32,访存时间只少掉激活的那一半(约 0.2%)
        let c4 = cost(&op, &sys, Bits::Int4, 1, 0.0);
        assert!(c4.memory_s > c.memory_s * 0.99);
    }

    #[test]
    fn efficiency_derates() {
        let mut sys = h100();
        sys.eff_compute = 0.5;
        let base = cost(&qkv_prefill(), &h100(), Bits::Bf16, 1, 0.0);
        let half = cost(&qkv_prefill(), &sys, Bits::Bf16, 1, 0.0);
        assert!((half.compute_s - 2.0 * base.compute_s).abs() < 2.0 * base.compute_s * 1e-9);
    }

    #[test]
    fn eff_mem_derates_memory() {
        let mut sys = h100();
        sys.eff_mem = 0.5;
        let base = cost(&qkv_prefill(), &h100(), Bits::Bf16, 1, 0.0);
        let half = cost(&qkv_prefill(), &sys, Bits::Bf16, 1, 0.0);
        assert!((half.memory_s - 2.0 * base.memory_s).abs() < 2.0 * base.memory_s * 1e-9);
        assert!((half.compute_s - base.compute_s).abs() < base.compute_s * 1e-9);
    }

    #[test]
    fn comm_only_op_is_comm_bound() {
        // Sync 算子:compute 与 memory 都是 0,只有通信时间;exec_s 取 comm_s
        let op = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 2048 * 4096,
            nodes: 8,
        };
        let c = cost(&op, &h100(), Bits::Bf16, 1, 1e-3);
        assert_eq!(derive_bound(c.compute_s, c.memory_s, c.comm_s), Bound::Comm);
        assert_eq!(Bound::Comm.label(), "Comm");
        assert_eq!(c.exec_s, 1e-3);
        assert_eq!(c.comm_s, 1e-3);

        assert_eq!(Bound::Compute.label(), "Compute");
        assert_eq!(Bound::Memory.label(), "Memory");
    }

    /// 钉死的格式:路由专家按 MXFP4 计字节与算力(0.25× bf16);注意力的 KV 按 FP4(+ 1/16 缩放)计字节,
    /// 但算力仍跟所选精度(FP4 缓存反量化后才进矩阵乘)。三个角色同一精度时 `cost_with` 与 `cost` 逐位相同。
    #[test]
    fn cost_with_roles_for_pinned_formats() {
        let sys = h100();
        let pinned = Formats {
            dense: Format::plain(Bits::Fp8),
            experts: Format::mx(Bits::Fp4),
            kv: Format {
                bits: Bits::Fp4,
                scale_block: 16,
            },
        };
        // 路由专家:batch 1 读 6 个专家(每个 3·2304·5120 个元素)
        let experts = Op::Experts {
            name: "experts",
            experts: 384,
            top_k: 6,
            dim: 2304,
            d: 5120,
            n: 1,
            res: Residency::DECODE,
        };
        let c = cost_with(&experts, &sys, &pinned, 1, 0.0);
        let elems = 6 * 3 * 2304 * 5120u64;
        let want_compute = elems as f64 * 0.25 / tflops_to_ops_per_sec(989.0);
        let want_memory = Format::mx(Bits::Fp4).mem_bytes(elems) as f64 / bw_gib_to_bytes(3400.0)
            + 2.0 * (6.0 * 5120.0) / bw_gib_to_bytes(18000.0);
        assert!((c.compute_s - want_compute).abs() < want_compute * 1e-9);
        assert!((c.memory_s - want_memory).abs() < want_memory * 1e-9);
        // 所选精度 fp8 下按单一精度算是 2 倍字节、2 倍算力时间
        let uniform = cost_with(&experts, &sys, &Formats::uniform(Bits::Fp8), 1, 0.0);
        assert!((uniform.compute_s - 2.0 * c.compute_s).abs() < 2.0 * c.compute_s * 1e-9);
        // 注意力:KV 字节按 FP4 + 1/16 缩放(2048 个键 × 512 维 → 589,824 B),算力按 fp8
        let logit = Op::Attn {
            name: "Logit Pre",
            kind: crate::ops::AttnKind::Logit,
            h: 64,
            m: 1,
            n: 2048,
            d: 512,
            hkv: 1,
            kv_dim: 512,
            res: Residency::DECODE,
        };
        let l = cost_with(&logit, &sys, &pinned, 1, 0.0);
        assert_eq!(logit.offchip_bytes_with(1, &pinned), 2048 * 512 * 9 / 16);
        // decode 的 Logit:查询(64 × 512)与分数矩阵(64 × 2048)在片上,各 1 B(fp8)
        let want_l = 589_824.0 / bw_gib_to_bytes(3400.0)
            + (64.0 * 512.0 + 64.0 * 2048.0) / bw_gib_to_bytes(18000.0);
        assert!((l.memory_s - want_l).abs() < want_l * 1e-9);
        let l8 = cost_with(&logit, &sys, &Formats::uniform(Bits::Fp8), 1, 0.0);
        assert!((l8.compute_s - l.compute_s).abs() < l.compute_s * 1e-9);
        // 所选 fp8 下 KV 是 1 B/元素:片外部分是 FP4 + 1/16 缩放的 16/9 倍
        let off_l = 589_824.0 / bw_gib_to_bytes(3400.0);
        assert!((l8.memory_s - l.memory_s - off_l * 7.0 / 9.0).abs() < off_l * 1e-6);
        // 三个角色同一精度:与 cost 逐位相同
        for bits in [Bits::Bf16, Bits::Fp8, Bits::Fp4] {
            for op in [&experts, &logit, &qkv_prefill()] {
                let a = cost(op, &sys, bits, 4, 1e-4);
                let b = cost_with(op, &sys, &Formats::uniform(bits), 4, 1e-4);
                assert_eq!(as_tuple(a), as_tuple(b));
            }
        }
    }

    fn as_tuple(c: OpCost) -> (f64, f64, f64, f64) {
        (c.compute_s, c.memory_s, c.comm_s, c.exec_s)
    }
}
