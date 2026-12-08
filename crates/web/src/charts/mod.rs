//! 三张图的 ECharts option 构造:roofline / 逐算子分解 / KV 增长。

use analyzer::analyze::Phase;
use analyzer::Bound;

/// 相位的展示名(图例、tooltip 与明细表共用)。
pub fn phase_label(p: Phase) -> &'static str {
    match p {
        Phase::Prefill => "Prefill",
        Phase::Decode => "Decode",
    }
}

/// 受限类型的中文文案。analyzer 的 `Bound::label()` 给的是英文短名;
/// tooltip 与明细表必须用同一套文案,不要一处「Compute」一处「计算受限」。
pub fn bound_zh(b: Bound) -> &'static str {
    match b {
        Bound::Compute => "计算受限",
        Bound::Memory => "访存受限",
        Bound::Comm => "通信",
    }
}

/// 线性轴上界:不小于 x 的「整刻度」(步长取 1 / 2 / 2.5 / 5 × 10^k,约 5 格)。
/// 工作点 2304 → 2500;否则 ECharts 会在 2,000 旁边再挤一个「2,304」。
/// 量程完全按 x 取:以前有个 0.2 的下限,极小量程(编辑器极值下 decode 相位
/// 总耗时 2.2e-8 ms)的柱子只占轴的千万分之一,画出来是空的。
pub fn nice_max(x: f64) -> f64 {
    // 非正 / NaN 一并挡掉:0 的 log10 是 -inf,会一路算出 NaN 轴
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let raw = x / 5.0;
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .into_iter()
        .find(|n| *n >= norm - 1e-9)
        .unwrap_or(10.0)
        * mag;
    (x / step).ceil() * step
}

/// log 轴上界:不小于 x 的最小 1 / 2 / 5 × 10^k。
///
/// decade 对齐(10^k)会让「量级恰好顶到 10^k」的数据贴住画布边:
/// peak 989 TFLOP/s 配 1.00P 上界,散点与屋顶线都压在顶边上,读不出余量。
/// 1-2-5 序列最多多留半个 decade,又不会像直接取 10^(k+1) 那样空掉整整一格。
pub fn nice_log_max(x: f64) -> f64 {
    // x <= 0 与 NaN 一并挡掉(NaN 的比较全是 false,靠 is_finite 收口)
    if x <= 0.0 || !x.is_finite() {
        return 1.0;
    }
    let mag = 10f64.powf(x.log10().floor());
    let norm = x / mag;
    let step = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .find(|n| *n >= norm - 1e-9)
        .unwrap_or(10.0);
    step * mag
}

pub mod breakdown;
pub mod kv_growth;
pub mod roofline;

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};
    use serde_json::Value;

    /// `"fn:NAME"` 与 `"theme:NAME"` 都是跨语言契约:glue.js 的 hydrate 找不到名字时
    /// 会把字符串原样交给 ECharts —— fn: 让坐标轴每格刻度显示字面量 "fn:commaTick",
    /// theme: 让标签底色变成字符串 "theme:panel"(canvas 上是一段黑底白字)。两者都
    /// 不报错、不失败,只能靠测试钉住:收集三张图 option 里所有引用,逐个确认 glue.js 的
    /// FNS 里有同名函数、THEME_COLORS 的 dark / light 两套里都有同名色。
    #[test]
    fn every_formatter_and_theme_token_exists_in_glue() {
        const GLUE: &str = include_str!("../../assets/js/glue.js");
        let sys = systems::get("H100_GPU").unwrap();
        let report = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &sys,
            &Analysis {
                batch_size: 8,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 8,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let options = [
            roofline::option(&report, &sys, Bits::Bf16),
            kv_growth::option(&report, 2048 + 256),
            breakdown::option(&report),
        ];
        let (mut fns, mut themes) = (Vec::new(), Vec::new());
        for o in &options {
            collect_tokens(o, &mut fns, &mut themes);
        }
        assert!(!fns.is_empty(), "三张图都用到 fn: formatter");
        for name in &fns {
            assert!(
                GLUE.contains(&format!("\n  {name}: (")),
                "glue.js 的 FNS 里没有 {name}"
            );
        }
        assert!(!themes.is_empty(), "应有 theme: 令牌(标签底色跟随主题)");
        for name in &themes {
            assert_eq!(
                GLUE.matches(&format!("{name}: \"#")).count(),
                2,
                "glue.js 的 THEME_COLORS 里 dark / light 都该有 {name}"
            );
        }
    }

    fn collect_tokens(v: &Value, fns: &mut Vec<String>, themes: &mut Vec<String>) {
        match v {
            Value::String(s) => {
                if let Some(name) = s.strip_prefix("fn:") {
                    fns.push(name.to_string());
                } else if let Some(name) = s.strip_prefix("theme:") {
                    themes.push(name.to_string());
                }
            }
            Value::Array(items) => items.iter().for_each(|i| collect_tokens(i, fns, themes)),
            Value::Object(map) => map.values().for_each(|v| collect_tokens(v, fns, themes)),
            _ => {}
        }
    }

    #[test]
    fn nice_max_picks_whole_ticks() {
        assert_eq!(nice_max(2304.0), 2500.0);
        assert_eq!(nice_max(4096.0), 5000.0);
        assert_eq!(nice_max(320.0), 400.0);
        assert_eq!(nice_max(1.0), 1.0);
    }

    /// 回归:量程曾有不小于 0.2 的下限,极小的相位总耗时在轴上只占千万分之一(柱子不可见)。
    #[test]
    fn nice_max_follows_tiny_ranges() {
        let m = nice_max(2.43e-8);
        assert!((2.43e-8..0.2).contains(&m), "nice_max(2.43e-8) = {m}");
        // 非正 / NaN 不 panic、不产出 NaN 轴
        for x in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                nice_max(x).is_finite() && nice_max(x) > 0.0,
                "nice_max({x})"
            );
        }
    }

    /// log 轴上界:必须 ≥ 输入,且只在 1-2-5 序列里取。
    #[test]
    fn nice_log_max_is_above_input_and_on_the_125_ladder() {
        for x in [1.0, 1.15e15, 3.5e3, 9.9e7, 4.02e3] {
            let m = nice_log_max(x);
            assert!(m >= x, "nice_log_max({x}) = {m} < {x}");
            let norm = m / 10f64.powf(m.log10().floor());
            assert!(
                [1.0, 2.0, 5.0].iter().any(|s| (norm - s).abs() < 1e-9),
                "nice_log_max({x}) = {m} 不在 1-2-5 序列上"
            );
        }
        // 恰好落在 decade 上时不再外扩:调用方负责先乘余量系数
        assert_eq!(nice_log_max(1.0e15), 1.0e15);
        // 非正数 / NaN 不 panic
        assert_eq!(nice_log_max(0.0), 1.0);
        assert_eq!(nice_log_max(f64::NAN), 1.0);
    }
}
