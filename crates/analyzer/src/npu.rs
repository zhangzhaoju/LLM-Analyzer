#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NpuSpec {
    pub name: &'static str,
    pub flops_tflops: f64,
    pub mem_size_gb: f64,
    pub mem_bw_gib: f64,
    pub icn_bw_gib: f64,
    pub icn_latency_us: f64,
    pub onchip_bw_gib: f64,
    pub eff_compute: f64,
    pub eff_mem: f64,
    pub eff_comm: f64,
}

pub mod systems {
    use super::NpuSpec;

    /// 静态系统表(name, Flops, Mem GB, BW GB/s, ICN GB/s, ICN_LL µs)
    static SYSTEMS: &[NpuSpec] = &[
        spec("A100_40GB_GPU", 312.0, 40.0, 1600.0, 150.0, 1.0),
        spec("A100_80GB_GPU", 312.0, 80.0, 2039.0, 150.0, 1.0),
        spec("H100_GPU", 989.0, 80.0, 3400.0, 450.0, 1.0),
        spec("GH200_GPU", 1979.0, 144.0, 4900.0, 450.0, 1.0),
        spec("B100", 3500.0, 192.0, 8000.0, 900.0, 0.25),
        spec("GB200", 4500.0, 192.0, 8000.0, 900.0, 0.25),
        spec("TPUv4", 275.0, 32.0, 1228.0, 24.0, 1.0),
        spec("TPUv5e", 197.0, 16.0, 820.0, 50.0, 1.0),
        spec("TPUv5p", 459.0, 95.0, 2765.0, 450.0, 1.0),
        spec("TPUv6", 926.0, 32.0, 1640.0, 100.0, 1.0),
        spec("MI300X", 1307.0, 192.0, 5300.0, 400.0, 1.0),
        spec("MI325X", 1307.0, 256.0, 6000.0, 400.0, 1.0),
        spec("Gaudi3", 1835.0, 128.0, 3675.0, 300.0, 1.0),
        // 昇腾系列(2026-12 添加)。Flops 取 FP16/BF16 峰值,多源核对:
        // 910B: FP16 320T(MirrorFrog 多源一致口径)/64GB HBM2e/600GB/s(B1/B2 版本);
        //       HCCS 片间 392GB/s。子版本(B1-B4)算力带宽有差异,以常用口径为准。
        // 910C: FP16 800T(华为路线图)/128GB/3.2TB/s;HCCS 784GB/s。
        // 950PR: FP8 1P → BF16 500T;HiBL 1.0 128GB/1.6TB/s(2026Q1 上市,HC'25 公布)。
        // 950DT: FP8 1P → BF16 500T;HiZQ 2.0(朱雀)144GB/4TB/s;互联 UnifiedBus 2TB/s。
        spec("Ascend910B", 320.0, 64.0, 600.0, 392.0, 1.0),
        spec("Ascend910C", 800.0, 128.0, 3200.0, 784.0, 1.0),
        spec("Ascend950PR", 500.0, 128.0, 1600.0, 2000.0, 1.0),
        spec("Ascend950DT", 500.0, 144.0, 4000.0, 2000.0, 1.0),
    ];

    const fn spec(
        name: &'static str,
        flops_tflops: f64,
        mem_size_gb: f64,
        mem_bw_gib: f64,
        icn_bw_gib: f64,
        icn_latency_us: f64,
    ) -> NpuSpec {
        NpuSpec {
            name,
            flops_tflops,
            mem_size_gb,
            mem_bw_gib,
            icn_bw_gib,
            icn_latency_us,
            // GenZ 的 NPU 构造默认 onchip_mem_bw=18000,且 get_inference_system
            // 从不按芯片覆盖它 —— 所有加速器共用同一个片上带宽假设。
            onchip_bw_gib: 18000.0,
            eff_compute: 1.0,
            eff_mem: 1.0,
            eff_comm: 1.0,
        }
    }

    pub fn get(name: &str) -> Option<NpuSpec> {
        SYSTEMS.iter().find(|s| s.name == name).copied()
    }

    pub fn all() -> impl Iterator<Item = NpuSpec> {
        SYSTEMS.iter().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h100_spec() {
        let s = systems::get("H100_GPU").unwrap();
        assert_eq!(s.flops_tflops, 989.0);
        assert_eq!(s.mem_bw_gib, 3400.0);
        assert_eq!(s.mem_size_gb, 80.0);
        assert_eq!(s.icn_latency_us, 1.0);
    }

    #[test]
    fn table_has_all_entries() {
        let names = [
            "A100_40GB_GPU",
            "A100_80GB_GPU",
            "H100_GPU",
            "GH200_GPU",
            "B100",
            "GB200",
            "TPUv4",
            "TPUv5e",
            "TPUv5p",
            "TPUv6",
            "MI300X",
            "MI325X",
            "Gaudi3",
            "Ascend910B",
            "Ascend910C",
            "Ascend950PR",
            "Ascend950DT",
        ];
        for n in names {
            assert!(systems::get(n).is_some(), "missing {}", n);
        }
        assert!(systems::get("nope").is_none());
    }

    #[test]
    fn ascend_specs() {
        let c = systems::get("Ascend910C").unwrap();
        assert_eq!(c.flops_tflops, 800.0);
        assert_eq!(c.mem_size_gb, 128.0);
        assert_eq!(c.mem_bw_gib, 3200.0);
        assert_eq!(c.icn_bw_gib, 784.0);
        let pr = systems::get("Ascend950PR").unwrap();
        let dt = systems::get("Ascend950DT").unwrap();
        // 同算力、不同内存方案:PR 低带宽大容量,DT 高带宽
        assert_eq!(pr.flops_tflops, dt.flops_tflops);
        assert!(dt.mem_bw_gib > pr.mem_bw_gib);
        assert!(dt.mem_size_gb > pr.mem_size_gb);
    }
}
