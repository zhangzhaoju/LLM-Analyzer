#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bits {
    Fp32,
    Bf16,
    Fp8,
    Int8,
    Int4,
    Fp4,
    Int2,
}

impl Bits {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Fp4 => "fp4",
            Self::Int2 => "int2",
        }
    }
}

/// GenZ compute_multiplier: 相对 bf16 峰值算力的时间折算
pub fn compute_multiplier(b: Bits) -> f64 {
    match b {
        Bits::Fp32 => 2.0,
        Bits::Bf16 => 1.0,
        Bits::Fp8 => 0.5,
        Bits::Int8 => 0.5,
        Bits::Int4 => 0.25,
        Bits::Fp4 => 0.25,
        Bits::Int2 => 0.125,
    }
}

/// 每元素字节数(有理数 分子/分母)。
///
/// 与 GenZ `GenZ/npu.py` 的 `mem_multiplier` 逐值一致:
/// fp32=4/1, bf16=2/1, fp8=1/1, int8=1/1, int4=1/2, fp4=1/2, int2=1/4。
///
/// 用有理数而不是 f64 的原因:sub-byte 精度(int4/fp4/int2)的每元素字节数小于 1,
/// 若直接 `mem_multiplier(bits) as u64` 会截断成 0 —— 整张算子表的访存量归零,
/// 显存报告与「访存受限」判定全部失真。有理数表是内存口径的唯一真源,
/// [`mem_multiplier`] 与 [`Format::bytes_ratio`] 由它派生。
pub(crate) fn mem_bytes_ratio(b: Bits) -> (u64, u64) {
    match b {
        Bits::Fp32 => (4, 1),
        Bits::Bf16 => (2, 1),
        Bits::Fp8 => (1, 1),
        Bits::Int8 => (1, 1),
        Bits::Int4 => (1, 2),
        Bits::Fp4 => (1, 2),
        Bits::Int2 => (1, 4),
    }
}

/// 元素数 → 字节数(四舍五入到整字节)。
///
/// 整数乘数精度(fp32/bf16/fp8/int8)的结果与整数乘法逐位相同,parity 金标准不受影响;
/// sub-byte 精度与 GenZ 的浮点字节数**绝对**误差 < 1 B(每张量四舍五入一次):
/// 相对误差在真实规模的模型上 < 1e-6,极小的自定义模型(编辑器允许的最小维度)上可达 ~0.8%,
/// 仍在 parity 的 1% 容差内。
/// 元素数过大导致字节数超出 u64 时饱和到 u64::MAX(而不是回绕)。
pub(crate) fn mem_bytes(elems: u64, b: Bits) -> u64 {
    Format::plain(b).mem_bytes(elems)
}

/// 字节/元素(浮点,与 GenZ mem_multiplier 一致;由有理数表派生,避免两处真源)
pub fn mem_multiplier(b: Bits) -> f64 {
    let (num, den) = mem_bytes_ratio(b);
    num as f64 / den as f64
}

/// 最大公约数(欧几里得;两者都 > 0 时才有意义)。
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// 一种存储 / 计算格式:元素格式 + 可选的 OCP MX 微缩放。
///
/// 模型可以把一部分权重或缓存**钉在 checkpoint 的格式上**,不随用户所选精度变 ——
/// DeepSeek-V4.1-Flash 的路由专家是 MXFP4、全局 KV 是 FP4,两处都是 QAT 训练出来的格式,
/// 换了就不再是那个模型。其余权重仍按所选精度([`Formats::dense`])。
///
/// 微缩放:每 `scale_block` 个元素再摊 1 字节缩放(E8M0 / E4M3)。fp4 + 32 → 17/32 B/元素,
/// fp4 + 16 → 9/16,fp8 + 32 → 33/32;`scale_block = 0` 就是精度本身。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// 元素格式:每元素字节数的基数,也是算力折算([`compute_multiplier`])的依据
    pub bits: Bits,
    /// 微缩放块大小(每多少个元素一个 1 字节的缩放);0 = 没有块缩放
    pub scale_block: u64,
}

impl Format {
    /// 没有块缩放的格式 = 精度本身。
    pub const fn plain(bits: Bits) -> Self {
        Self {
            bits,
            scale_block: 0,
        }
    }

    /// OCP MX 微缩放:每 32 个元素一个 E8M0 缩放字节。
    pub const fn mx(bits: Bits) -> Self {
        Self {
            bits,
            scale_block: 32,
        }
    }

    /// 每元素字节数(有理数,约到最简,含块缩放的摊销):`bits` 的比例 + 1 / scale_block。
    pub fn bytes_ratio(self) -> (u64, u64) {
        let (num, den) = mem_bytes_ratio(self.bits);
        if self.scale_block == 0 {
            return (num, den);
        }
        let num = num.saturating_mul(self.scale_block).saturating_add(den);
        let den = den.saturating_mul(self.scale_block);
        let g = gcd(num, den);
        (num / g, den / g)
    }

    /// 元素数 → 字节数(四舍五入到整字节;饱和不回绕),口径同 [`mem_bytes`]。
    pub fn mem_bytes(self, elems: u64) -> u64 {
        let (num, den) = self.bytes_ratio();
        let scaled = (elems as u128) * (num as u128);
        let den = den as u128;
        u64::try_from((scaled + den / 2) / den).unwrap_or(u64::MAX)
    }

    /// 字节 / 元素(浮点)
    pub fn bytes_per_elem(self) -> f64 {
        let (num, den) = self.bytes_ratio();
        num as f64 / den as f64
    }

    /// 相对 bf16 峰值算力的时间折算,只看元素格式。
    pub fn compute_multiplier(self) -> f64 {
        compute_multiplier(self.bits)
    }

    /// 展示名:精度本身,或「精度 + 缩放」(带块缩放;块大小见 [`Self::scale_block`])
    pub fn label(self) -> &'static str {
        if self.scale_block == 0 {
            self.bits.label()
        } else {
            match self.bits {
                Bits::Fp32 => "fp32+缩放",
                Bits::Bf16 => "bf16+缩放",
                Bits::Fp8 => "fp8+缩放",
                Bits::Int8 => "int8+缩放",
                Bits::Int4 => "int4+缩放",
                Bits::Fp4 => "fp4+缩放",
                Bits::Int2 => "int2+缩放",
            }
        }
    }
}

/// 一次分析里三个张量角色实际使用的格式。
///
/// `dense` 是用户所选精度;`experts`(路由专家权重)与 `kv`(KV cache)取模型钉死的 checkpoint 格式,
/// 没有钉死时也是所选精度。算子本身不知道模型,所以由 `analyze` 从 `(ModelConfig, Bits)` 派生后传进来。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Formats {
    /// GEMM 权重与全部激活 / 输出
    pub dense: Format,
    /// 路由专家(`Op::Experts` 的 w)
    pub experts: Format,
    /// KV cache(`Op::Attn` 的 w 与 KV / 窗口状态的容量)
    pub kv: Format,
}

impl Formats {
    /// 三个角色都是同一精度(没有钉死格式的模型)。
    pub const fn uniform(bits: Bits) -> Self {
        let f = Format::plain(bits);
        Self {
            dense: f,
            experts: f,
            kv: f,
        }
    }

    /// 三个角色是否都是同一精度 —— 是的话各处字节换算走原来的整块公式(逐位不变)。
    pub fn is_uniform(self) -> bool {
        self.dense == self.experts && self.experts == self.kv && self.dense.scale_block == 0
    }
}

pub const TERA: f64 = 1e12; // FLOP/s 的 SI 前缀
pub const GIB: f64 = 1_073_741_824.0; // 2^30,GenZ 带宽前缀

pub(crate) fn bw_gib_to_bytes(g: f64) -> f64 {
    g * GIB
}

/// GenZ: GB→MB→B 均为二进制
pub(crate) fn mem_gb_to_bytes(gb: f64) -> f64 {
    gb * 1024.0 * 1_048_576.0
}

/// MAC/s
pub(crate) fn tflops_to_ops_per_sec(t: f64) -> f64 {
    t * TERA / 2.0
}

#[cfg(test)]
mod tests {
    use crate::units::*;

    #[test]
    fn bit_multipliers_match_genz() {
        assert_eq!(compute_multiplier(Bits::Fp32), 2.0);
        assert_eq!(compute_multiplier(Bits::Bf16), 1.0);
        assert_eq!(compute_multiplier(Bits::Fp8), 0.5);
        assert_eq!(compute_multiplier(Bits::Int8), 0.5);
        assert_eq!(compute_multiplier(Bits::Int4), 0.25);
        assert_eq!(mem_multiplier(Bits::Bf16), 2.0);
        assert_eq!(mem_multiplier(Bits::Fp8), 1.0);
        assert_eq!(mem_multiplier(Bits::Int4), 0.5);
        assert_eq!(mem_multiplier(Bits::Fp32), 4.0);
        assert_eq!(mem_multiplier(Bits::Fp4), 0.5);
        assert_eq!(mem_multiplier(Bits::Int2), 0.25);
    }

    /// sub-byte 精度的每元素字节数 < 1,截断成 u64 会归零(见 mem_bytes_ratio 文档)。
    #[test]
    fn sub_byte_ratios_are_not_truncated() {
        assert_eq!(mem_bytes_ratio(Bits::Int4), (1, 2));
        assert_eq!(mem_bytes_ratio(Bits::Fp4), (1, 2));
        assert_eq!(mem_bytes_ratio(Bits::Int2), (1, 4));
        // 曾经的真 bug:0.5 as u64 == 0
        assert_eq!(mem_multiplier(Bits::Int4) as u64, 0);
        assert_ne!(mem_bytes(1024, Bits::Int4), 0);
    }

    #[test]
    fn mem_bytes_matches_genz_multiplier() {
        // 整数乘数:与整数乘法逐位相同(parity 金标准不受影响)
        for (b, per) in [
            (Bits::Fp32, 4u64),
            (Bits::Bf16, 2),
            (Bits::Fp8, 1),
            (Bits::Int8, 1),
        ] {
            for elems in [0u64, 1, 2, 7, 4096, 8_029_995_008] {
                assert_eq!(mem_bytes(elems, b), elems * per, "{b:?} elems={elems}");
            }
        }
        // sub-byte:四舍五入到整字节
        assert_eq!(mem_bytes(1024, Bits::Int4), 512);
        assert_eq!(mem_bytes(1024, Bits::Int2), 256);
        // 0.5 B → 1 B(0.25 B → 0 B)
        assert_eq!(mem_bytes(1, Bits::Int4), 1);
        assert_eq!(mem_bytes(1, Bits::Int2), 0);
        // 3 个 int4 元素 = 1.5 B → 2 B
        assert_eq!(mem_bytes(3, Bits::Int4), 2);
        // 整数乘数下与 mem_multiplier 完全一致
        let elems = 8_029_995_008u64;
        for b in [Bits::Fp32, Bits::Bf16, Bits::Fp8, Bits::Int8] {
            assert_eq!(mem_bytes(elems, b) as f64, elems as f64 * mem_multiplier(b));
        }
    }

    #[test]
    fn mem_bytes_saturates_instead_of_wrapping() {
        assert_eq!(mem_bytes(u64::MAX, Bits::Fp32), u64::MAX);
        assert_eq!(mem_bytes(u64::MAX, Bits::Bf16), u64::MAX);
    }

    /// 微缩放格式:每 32(或 16)个元素再摊 1 字节缩放;没有缩放的格式与精度本身逐位相同。
    #[test]
    fn format_bytes_ratio_adds_the_block_scale() {
        assert_eq!(Format::mx(Bits::Fp4).bytes_ratio(), (17, 32));
        assert_eq!(Format::mx(Bits::Fp8).bytes_ratio(), (33, 32));
        assert_eq!(
            Format {
                bits: Bits::Fp4,
                scale_block: 16
            }
            .bytes_ratio(),
            (9, 16)
        );
        assert_eq!(Format::plain(Bits::Fp4).bytes_ratio(), (1, 2));
        // DeepSeek-V4.1-Flash 的三个数:路由专家 543.58B 元素 → 288.78 GB;每 token 的主 KV 720 B、indexer 键 170 B
        assert_eq!(
            Format::mx(Bits::Fp4).mem_bytes(543_581_798_400),
            288_777_830_400
        );
        assert_eq!(
            Format {
                bits: Bits::Fp4,
                scale_block: 16
            }
            .mem_bytes(1_280),
            720
        );
        assert_eq!(Format::mx(Bits::Fp4).mem_bytes(320), 170);
        // 没有缩放:与 mem_bytes 逐位相同(含四舍五入与饱和)
        for b in [Bits::Fp32, Bits::Bf16, Bits::Fp8, Bits::Fp4, Bits::Int2] {
            for elems in [0u64, 1, 3, 1024, 8_029_995_008, u64::MAX] {
                assert_eq!(
                    Format::plain(b).mem_bytes(elems),
                    mem_bytes(elems, b),
                    "{b:?} elems={elems}"
                );
            }
        }
        // 饱和:每元素字节 ≥ 1 的格式在 u64::MAX 元素上饱和到 u64::MAX;fp4 + mx 不到 1 B/元素,不会溢出
        assert_eq!(Format::mx(Bits::Fp8).mem_bytes(u64::MAX), u64::MAX);
        assert_eq!(
            Format::mx(Bits::Fp4).mem_bytes(u64::MAX),
            (u64::MAX as u128 * 17 / 32) as u64
        );
        assert_eq!(Format::mx(Bits::Fp4).compute_multiplier(), 0.25);
        assert_eq!(Format::mx(Bits::Fp8).compute_multiplier(), 0.5);
        assert_eq!(Format::plain(Bits::Fp8).label(), "fp8");
        assert_eq!(Format::mx(Bits::Fp4).label(), "fp4+缩放");
        assert_eq!(
            Format {
                bits: Bits::Fp4,
                scale_block: 16
            }
            .label(),
            "fp4+缩放"
        );
        // uniform:三个角色同一精度;任何一个钉死就不再是 uniform
        assert!(Formats::uniform(Bits::Fp8).is_uniform());
        assert!(!Formats {
            dense: Format::plain(Bits::Fp8),
            experts: Format::mx(Bits::Fp4),
            kv: Format::plain(Bits::Fp8),
        }
        .is_uniform());
    }

    #[test]
    fn bw_uses_binary_prefix() {
        // GenZ: 3400 "GB/s" 实为 GiB/s
        assert_eq!(bw_gib_to_bytes(3400.0), 3400.0 * 1_073_741_824.0);
        assert_eq!(mem_gb_to_bytes(80.0), 80.0 * 1024.0 * 1_048_576.0);
    }
}
