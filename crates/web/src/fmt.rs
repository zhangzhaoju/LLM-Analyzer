/// 格式化辅助:时间 / 容量 / 吞吐 / 计数。
/// 容量一律走 [`bytes`](分档到 B / KiB / MiB / GiB):固定按 GiB 显示会把小模型
/// 的显存全部四舍五入成「0.00 GiB」。
/// 毫秒自适应:<1ms 显示 µs;否则 ms。3 位有效数字。非有限值 → "—"。
pub fn ms(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    if v > 0.0 && v < 1.0 {
        sig3(v * 1000.0, "µs")
    } else {
        sig3(v, "ms")
    }
}

/// 计数(参数量、MACs)自适应:M / G / T,2 位小数;不足 1e6 显示整数。非有限值 → "—"。
pub fn count(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    if v >= 1e12 {
        format!("{:.2} T", v / 1e12)
    } else if v >= 1e9 {
        format!("{:.2} G", v / 1e9)
    } else if v >= 1e6 {
        format!("{:.2} M", v / 1e6)
    } else {
        format!("{v:.0}")
    }
}

/// 字节单位档(二进制前缀,与 GenZ 一致)。
const BYTE_UNITS: [(&str, f64); 4] = [
    ("B", 1.0),
    ("KiB", 1024.0),
    ("MiB", 1_048_576.0),
    ("GiB", 1_073_741_824.0),
];

/// 按单位档格式化字节:`decimals(i)` 给出第 i 档的小数位。
/// 先按阈值选档,再看四舍五入有没有把数值顶到 1024(如 1 GiB 差 1 字节的
/// 1023.99999 MiB → "1024.0 MiB"):有就升一档,得到「1.00 GiB」。
fn bytes_units(v: f64, decimals: impl Fn(usize) -> usize) -> String {
    let mut i = BYTE_UNITS
        .iter()
        .rposition(|(_, scale)| v >= *scale)
        .unwrap_or(0);
    loop {
        let scaled = format!("{:.*}", decimals(i), v / BYTE_UNITS[i].1);
        let bumped = scaled.parse::<f64>().is_ok_and(|n| n >= 1024.0);
        if !bumped || i + 1 >= BYTE_UNITS.len() {
            return format!("{scaled} {}", BYTE_UNITS[i].0);
        }
        i += 1;
    }
}

/// 字节自适应:B / KiB / MiB / GiB,字节档取整、其余 2 位小数。非有限值 → "—"。
pub fn bytes(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    bytes_units(v, |i| if i == 0 { 0 } else { 2 })
}

/// 字节自适应的紧凑版(明细表与 tooltip 用):B / KiB / MiB(1 位小数),GiB 2 位。
/// 收 f64:明细表的相位小计是 f64 累加(各算子的 u64 相加可能超出 u64)。非有限值 → "—"。
pub fn bytes_short(bytes: f64) -> String {
    if !bytes.is_finite() {
        return "—".to_string();
    }
    bytes_units(bytes, |i| match i {
        0 => 0,
        3 => 2,
        _ => 1,
    })
}

/// tok/s,千分位分隔。非有限值 → "—"。
pub fn tps(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    // 不足 1 tok/s 时保留两位小数(否则 0.33 会被四舍五入成「0」);个位只有一位,不用分组
    if v == 0.0 {
        return "0".to_string();
    }
    if v < 1.0 {
        return format!("{v:.2}");
    }
    let int = format!("{v:.0}");
    let neg = int.starts_with('-');
    let digits = if neg { &int[1..] } else { int.as_str() };
    let mut grouped = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(c);
    }
    if neg {
        grouped.insert(0, '-');
    }
    grouped
}

/// 3 位有效数字 + 单位。
fn sig3(v: f64, unit: &str) -> String {
    if v == 0.0 {
        return format!("0 {unit}");
    }
    let mag = v.abs().log10().floor() as i32;
    // 先四舍五入到 3 位有效数字
    let scale = 10f64.powi(mag - 2);
    let v = (v / scale).round() * scale;
    let mag = v.abs().log10().floor() as i32;
    let digits = (2 - mag).clamp(0, 20) as usize;
    let scaled = format!("{v:.digits$}");
    // 去掉多余尾零(仅当存在小数点时)
    let trimmed = if scaled.contains('.') {
        scaled.trim_end_matches('0').trim_end_matches('.')
    } else {
        &scaled
    };
    format!(
        "{} {}",
        if trimmed.is_empty() { "0" } else { trimmed },
        unit
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ms_formats() {
        assert_eq!(ms(0.5), "500 µs");
        assert_eq!(ms(12.34), "12.3 ms");
        assert_eq!(ms(1234.0), "1230 ms");
    }

    #[test]
    fn ms_non_finite_is_dash() {
        assert_eq!(ms(f64::NAN), "—");
        assert_eq!(ms(f64::INFINITY), "—");
    }

    #[test]
    fn bytes_formats() {
        assert_eq!(bytes(131_072.0), "128.00 KiB");
        assert_eq!(bytes(2.5 * 1024.0 * 1024.0), "2.50 MiB");
        assert_eq!(bytes(3.0 * 1024.0 * 1024.0 * 1024.0), "3.00 GiB");
        assert_eq!(bytes(f64::NAN), "—");
    }

    #[test]
    fn count_formats() {
        assert_eq!(count(8_029_995_008.0), "8.03 G");
        assert_eq!(count(70.55e9), "70.55 G");
        assert_eq!(count(1.5e12), "1.50 T");
        assert_eq!(count(123_456.0), "123456");
    }

    #[test]
    fn count_non_finite_is_dash() {
        assert_eq!(count(f64::NAN), "—");
    }

    /// 回归:MACs 曾只有 T/G 两档,百万级工作量被显示成「0.00 G」——
    /// 8B、b=1、输入 256、输出 64 时 decode Logit 只有 ≈1.3e6 MACs,
    /// 明细表与 roofline tooltip 里看起来像「没干活」。
    #[test]
    fn count_formats_small_values() {
        assert_eq!(count(2.5e12), "2.50 T");
        assert_eq!(count(123.4e9), "123.40 G");
        assert_eq!(count(1_310_720.0), "1.31 M");
    }

    /// 回归:0 字节显示成「0.0 MiB」,1 GiB 差 1 字节显示成「1024.0 MiB」,
    /// 1 字节显示成「0.00 KiB」—— 没有字节档,也不处理单位边界的进位。
    #[test]
    fn bytes_have_a_byte_unit_and_carry_at_boundaries() {
        const GIB: u64 = 1_073_741_824;
        assert_eq!(bytes_short(0.0), "0 B");
        assert_eq!(bytes_short(1.0), "1 B");
        assert_eq!(bytes_short(1023.0), "1023 B");
        assert_eq!(bytes_short(1024.0), "1.0 KiB");
        assert_eq!(bytes_short((GIB - 1) as f64), "1.00 GiB");
        // 相位小计的 f64 累加可能超出 u64:仍按字节档格式化,不回绕(2^64 B = 2^34 GiB)
        assert_eq!(
            bytes_short(18_446_744_073_709_551_616.0),
            "17179869184.00 GiB"
        );
        assert_eq!(bytes_short(f64::NAN), "—");
        assert_eq!(bytes(1.0), "1 B");
        assert_eq!(bytes(1024.0 * 1024.0 - 0.4), "1.00 MiB");
        assert_eq!(bytes(1024.0 * 1024.0 * 1024.0 - 1.0), "1.00 GiB");
    }

    /// 回归:不足 1 tok/s 时 `{v:.0}` 把 0.33 显示成「0」
    /// (自定义模型层数/维度拉满时 TPOT 可达数秒,batch=1 的吞吐就落在这个区间)。
    #[test]
    fn tps_keeps_two_decimals_below_one() {
        assert_eq!(tps(1234.0), "1,234");
        assert_eq!(tps(42.0), "42");
        assert_eq!(tps(1234567.0), "1,234,567");
        assert_eq!(tps(0.0), "0");
        assert_eq!(tps(0.33), "0.33");
        assert_eq!(tps(0.999), "1.00");
    }

    #[test]
    fn tps_non_finite_is_dash() {
        assert_eq!(tps(f64::NAN), "—");
        assert_eq!(tps(f64::INFINITY), "—");
    }
}
