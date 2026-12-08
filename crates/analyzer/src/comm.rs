use crate::npu::NpuSpec;
use crate::ops::Collective;
use crate::units::{bw_gib_to_bytes, mem_multiplier, Bits};

/// 环形 AllReduce 秒数。data 字节,N 个节点。
/// GenZ collective_times.py: 5e-6 + 2(N-1)·lat + 2(N-1)·(data/N)/BW,再除 eff_comm
pub(crate) fn all_reduce_s(data: f64, nodes: u32, sys: &NpuSpec) -> f64 {
    if data == 0.0 || nodes <= 1 {
        return 0.0;
    }
    let n = f64::from(nodes);
    let hops = n - 1.0;
    let lat_s = sys.icn_latency_us * 1e-6;
    let t = 5e-6 + 2.0 * hops * lat_s + 2.0 * hops * (data / n) / bw_gib_to_bytes(sys.icn_bw_gib);
    t / sys.eff_comm
}

/// 环形 AllGather 秒数。GenZ: 5e-6 + (N-1)·lat + (N-1)·(data/N)/BW,再除 eff_comm
pub(crate) fn all_gather_s(data: f64, nodes: u32, sys: &NpuSpec) -> f64 {
    if data == 0.0 || nodes <= 1 {
        return 0.0;
    }
    let n = f64::from(nodes);
    let hops = n - 1.0;
    let lat_s = sys.icn_latency_us * 1e-6;
    let t = 5e-6 + hops * lat_s + hops * (data / n) / bw_gib_to_bytes(sys.icn_bw_gib);
    t / sys.eff_comm
}

/// Op::Sync → 环形集合通信时间。
/// data = elems·batch·mem_multiplier(bits) 字节;AllReduce/AllGather 分派;其余 Op → 0
pub fn sync_time_s(op: &crate::ops::Op, sys: &NpuSpec, bits: Bits, batch: u64) -> f64 {
    match op {
        crate::ops::Op::Sync {
            coll, elems, nodes, ..
        } => {
            // GenZ: communication_data = batch · M · N 元素(elems 已存 M·N)
            // 这里刻意用浮点字节数(与 GenZ collective_times 的入参口径一致),
            // 不走 units::mem_bytes 的整字节四舍五入 —— 通信量本身允许非整数字节,
            // 且这里只影响时间常数项,不影响显存报告。
            let data = *elems as f64 * batch as f64 * mem_multiplier(bits);
            match coll {
                Collective::AllReduce => all_reduce_s(data, *nodes, sys),
                Collective::AllGather => all_gather_s(data, *nodes, sys),
            }
        }
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::systems;
    use crate::ops::{Op, Residency};

    const H100: fn() -> NpuSpec = || systems::get("H100_GPU").unwrap();

    #[test]
    fn all_reduce_h100_bf16_golden() {
        // python3: data=2048*4096*2=16777216, bw=450*2**30, N=8
        // 5e-6 + 2*7*1e-6 + 2*7*(16777216/8)/(450*2**30) = 7.976388888888889e-05
        let sys = H100();
        let t = all_reduce_s(2048.0 * 4096.0 * 2.0, 8, &sys);
        assert!((t - 7.976_388_888_888_889e-5).abs() < 1e-15, "{t:e}");
    }

    #[test]
    fn all_gather_h100_bf16_golden() {
        // python3: 5e-6 + 7*1e-6 + 7*(16777216/8)/(450*2**30) = 4.2381944444444444e-05
        let sys = H100();
        let t = all_gather_s(2048.0 * 4096.0 * 2.0, 8, &sys);
        assert!((t - 4.238_194_444_444_444_4e-5).abs() < 1e-15, "{t:e}");
    }

    #[test]
    fn all_reduce_double_all_gather() {
        // 环形 AR = 2×(AG 传输+延迟)+ 相同启动项
        let sys = H100();
        let ar = all_reduce_s(16_777_216.0, 8, &sys);
        let ag = all_gather_s(16_777_216.0, 8, &sys);
        let startup = 5e-6;
        assert!((ar - (2.0 * (ag - startup) + startup)).abs() < 1e-18);
    }

    #[test]
    fn degenerate_zero_data() {
        let sys = H100();
        assert_eq!(all_reduce_s(0.0, 8, &sys), 0.0);
        assert_eq!(all_gather_s(0.0, 8, &sys), 0.0);
    }

    #[test]
    fn degenerate_single_node() {
        let sys = H100();
        assert_eq!(all_reduce_s(16_777_216.0, 1, &sys), 0.0);
        assert_eq!(all_gather_s(16_777_216.0, 1, &sys), 0.0);
    }

    #[test]
    fn eff_comm_half_doubles_time() {
        let mut sys = H100();
        let full = all_reduce_s(16_777_216.0, 8, &sys);
        sys.eff_comm = 0.5;
        let half = all_reduce_s(16_777_216.0, 8, &sys);
        assert!((half - 2.0 * full).abs() < 1e-18, "{half:e} vs {full:e}");
    }

    #[test]
    fn eff_comm_half_doubles_all_gather() {
        let mut sys = H100();
        let full = all_gather_s(16_777_216.0, 8, &sys);
        sys.eff_comm = 0.5;
        assert!((all_gather_s(16_777_216.0, 8, &sys) - 2.0 * full).abs() < 1e-18);
    }

    #[test]
    fn latency_is_converted_us_to_s() {
        // 仅延迟项:AR = 5e-6 + 2*7*1e-6,数据取 0 但绕过退化分支 → 用手写 spec
        let sys = NpuSpec {
            name: "lat",
            flops_tflops: 0.0,
            mem_size_gb: 0.0,
            mem_bw_gib: 0.0,
            icn_bw_gib: 1e12, // 带宽项可忽略
            icn_latency_us: 2.5,
            onchip_bw_gib: 0.0,
            eff_compute: 1.0,
            eff_mem: 1.0,
            eff_comm: 1.0,
        };
        let t = all_reduce_s(1.0, 8, &sys);
        assert!((t - (5e-6 + 14.0 * 2.5e-6)).abs() < 1e-12);
    }

    #[test]
    fn sync_all_reduce_includes_batch() {
        let sys = H100();
        let op = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 2048 * 4096,
            nodes: 8,
        };
        let t = sync_time_s(&op, &sys, Bits::Bf16, 1);
        assert!((t - 7.976_388_888_888_889e-5).abs() < 1e-15, "{t:e}");
        // batch=4 → 传输项×4,启动与延迟不变
        let t4 = sync_time_s(&op, &sys, Bits::Bf16, 4);
        let base = 5e-6 + 14e-6;
        assert!((t4 - (base + 4.0 * (t - base))).abs() < 1e-15);
    }

    #[test]
    fn sync_all_gather_and_bits_scale() {
        let sys = H100();
        let op = Op::Sync {
            name: "AG",
            coll: Collective::AllGather,
            elems: 2048 * 4096,
            nodes: 8,
        };
        let t = sync_time_s(&op, &sys, Bits::Bf16, 1);
        assert!((t - 4.238_194_444_444_444_4e-5).abs() < 1e-15);
        // fp32 字节数×2 → 传输项×2
        let t32 = sync_time_s(&op, &sys, Bits::Fp32, 1);
        let base = 5e-6 + 7e-6;
        assert!((t32 - (base + 2.0 * (t - base))).abs() < 1e-15);
    }

    #[test]
    fn sync_non_sync_op_is_zero() {
        let sys = H100();
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: crate::ops::OpCategory::QKVO,
        };
        assert_eq!(sync_time_s(&op, &sys, Bits::Bf16, 1), 0.0);
    }
}
