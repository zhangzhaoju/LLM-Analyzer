//! 经典 Roofline 图的 ECharts option 构造(log-log)。
//!
//! - x 轴:算子强度 FLOP / **片外** Byte(log)—— 只认经过片外带宽的流量
//!   (`OpStat::offchip_bytes`)。驻留片上的激活不过片外带宽;若按总流量算,
//!   片上占比大的算子(prefill Logit/Attend)会浮在斜屋顶上方,看起来像跑赢了带宽。
//! - y 轴:可达吞吐 FLOP/s(log)
//! - 屋顶线:y = min(peak_flops, x × BW_eff),按当前系统/精度计算
//! - 算子散点:prefill/decode 两相分色,气泡大小 ∝ ms(平方根映射)
//! - intensity==0 或 attained==0 的算子(纯通信)不画(log 轴无意义)

use super::{bound_zh, nice_log_max, phase_label};
use analyzer::analyze::Phase;
use analyzer::npu::NpuSpec;
use analyzer::units::{compute_multiplier, GIB, TERA};
use analyzer::{Bits, Report};
use serde_json::{json, Value};

/// 屋顶线绘制点数
const ROOF_POINTS: usize = 200;
/// 气泡尺寸范围(像素直径)。
/// 上限刻意压小:prefill 的 Logit / Attend 算子强度与耗时都很接近,
/// 气泡太大会糊成一团,看不出是几个点。
const BUBBLE_MIN: f64 = 6.0;
const BUBBLE_MAX: f64 = 26.0;
/// 轴上界的余量系数:数据最大值先乘它再取 1-2-5 上界。
/// 1.15 足以让峰值线/最右点离开画布边,又不会多占一整格 decade。
const AXIS_HEADROOM: f64 = 1.15;
/// 轴下界的余量(decade):最小值先减它再向下取整到 decade。
/// 只垫 0.15 格 —— 以前垫整整一格,最左/最下的点离画布边还有一个 decade 的空白,
/// 屋顶线只占画布的上半截(实测 8B/H100:y 轴 100G..2P 共 4.3 格,数据全在顶部 1.3 格)。
/// 0.15 格在 400px 高的图上约 18px,仍大于最大气泡的半径(13px),点不会被裁。
const AXIS_PAD: f64 = 0.15;

/// 当前精度下的有效峰值 FLOP/s(bf16 峰值 / compute_multiplier × eff_compute)。
pub fn peak_flops(sys: &NpuSpec, bits: Bits) -> f64 {
    sys.flops_tflops * TERA / compute_multiplier(bits) * sys.eff_compute
}

/// 有效片外带宽 B/s。
pub fn bw_eff(sys: &NpuSpec) -> f64 {
    sys.mem_bw_gib * GIB * sys.eff_mem
}

/// 是否存在画不进 roofline 的算子(强度或吞吐为 0 的纯通信算子)。
fn skips_any(report: &Report) -> bool {
    report
        .per_op
        .iter()
        .any(|o| o.intensity <= 0.0 || o.attained_flops <= 0.0)
}

fn compute_precisions(report: &Report, dense: Bits) -> Vec<Bits> {
    let mut precisions = vec![dense];
    for op in &report.per_op {
        if op.macs > 0 && !precisions.contains(&op.compute_bits) {
            precisions.push(op.compute_bits);
        }
    }
    precisions
}

/// 面板头副标题:精度、峰值算力与片外带宽;有通信算子(TP>1)时注明其不参与 roofline。
pub fn subtitle(report: &Report, sys: &NpuSpec, bits: Bits) -> String {
    let peaks = compute_precisions(report, bits)
        .into_iter()
        .map(|precision| {
            format!(
                "{} · peak {:.0} TFLOP/s",
                precision.label(),
                peak_flops(sys, precision) / TERA
            )
        })
        .collect::<Vec<_>>()
        .join(" / ");
    format!(
        "{peaks} · BW {:.1} TB/s{}",
        bw_eff(sys) / 1e12,
        if skips_any(report) {
            " · 通信算子不参与 roofline"
        } else {
            ""
        }
    )
}

/// 构造 roofline option。sys 为当前生效系统(Report 的算子也按同一系统/精度算出)。
pub fn option(report: &Report, sys: &NpuSpec, bits: Bits) -> Value {
    let precisions = compute_precisions(report, bits);
    let bw = bw_eff(sys);

    // 可画算子:强度与吞吐均 > 0(排除纯通信算子;是否有被排除的见 subtitle 的注脚)
    let plottable: Vec<_> = report
        .per_op
        .iter()
        .filter(|o| o.intensity > 0.0 && o.attained_flops > 0.0)
        .collect();

    // x 范围:下界按数据 decade 对齐(垫 AXIS_PAD),保证 log 轴刻度落在 10^k 上;
    // 上界直接对数据最大值取 1-2-5(不再先 ceil 到 decade —— 那会与余量系数叠加,
    // 最右点右边空出整整一格)。
    // 纯按数据定,不设写死的上下限 —— 上限曾是 1e4 且只会收窄,
    // 405B 的 FFN(片外强度 ≈1.2e4)就被静默裁到图外。
    let (mut lo, mut hi) = (1.0, 1e3);
    if !plottable.is_empty() {
        let d: Vec<_> = plottable.iter().map(|o| o.intensity.log10()).collect();
        let dmin = d.iter().cloned().fold(f64::INFINITY, f64::min);
        let dmax = d.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        lo = 10f64.powf((dmin - AXIS_PAD).floor());
        hi = 10f64.powf(dmax);
    }
    hi = nice_log_max(hi * AXIS_HEADROOM);

    // y 范围:散点与屋顶线 min(peak, x·bw) 的下界/上界各留余量
    let mut y_lo = lo * bw;
    let mut y_hi: f64 = 0.0;
    for precision in &precisions {
        let peak = peak_flops(sys, *precision);
        y_lo = y_lo.min(peak);
        y_hi = y_hi.max(peak);
    }
    for o in &plottable {
        y_lo = y_lo.min(o.attained_flops);
        y_hi = y_hi.max(o.attained_flops);
    }
    // 下界 decade 对齐(垫 AXIS_PAD),避免 log 轴出现 2.4169… 之类的非整刻度;
    // 上界取 1-2-5 —— peak 989 TFLOP/s 配 decade 上界 1.00P 时,屋顶平台与
    // Prefill 点簇整排压在画布顶边(实测),读不出「离峰值还有多远」。
    y_lo = 10f64.powf((y_lo.log10() - AXIS_PAD).floor()).max(1e6);
    y_hi = nice_log_max(y_hi * AXIS_HEADROOM);

    let mut series = Vec::new();
    let mut legend = vec!["Prefill".to_owned(), "Decode".to_owned()];
    for precision in &precisions {
        let peak = peak_flops(sys, *precision);
        let roof_data: Vec<_> = (0..ROOF_POINTS)
            .map(|i| {
                let x = lo * (hi / lo).powf(i as f64 / (ROOF_POINTS - 1) as f64);
                (x, peak.min(x * bw))
            })
            .collect();
        let name = if precisions.len() == 1 {
            "Roofline".to_owned()
        } else {
            format!("Roofline · {}", precision.label())
        };
        legend.push(name.clone());
        series.push(json!({
            "name": name,
            "type": "line",
            "data": roof_data,
            "symbol": "none",
            "smooth": false,
            "lineStyle": {
                "color": "theme:roof",
                "width": 2,
                "type": if *precision == bits { "solid" } else { "dashed" }
            },
            "itemStyle": { "color": "theme:roof" },
            "tooltip": { "formatter": "fn:roofTip" },
            "z": 1
        }));
    }

    // 散点:气泡 ∝ sqrt(ms),tooltip 内容编码进 name(ECharts 字符串 formatter)
    let max_ms = plottable
        .iter()
        .map(|o| o.ms)
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let scatter = |phase: Phase, color: &str| -> Value {
        let data: Vec<Value> = plottable
            .iter()
            .filter(|o| o.phase == phase)
            .map(|o| {
                let size = (BUBBLE_MIN + (o.ms / max_ms).sqrt() * (BUBBLE_MAX - BUBBLE_MIN))
                    .clamp(BUBBLE_MIN, BUBBLE_MAX);
                // 分行用 <br/>,并且 tooltip 必须走不转义的函数 formatter(glue.js nameTip):
                // 字符串模板 "{b}" 会把 <br/> 转义成字面文本;ECharts 的 tooltip 容器又是
                // white-space:nowrap,裸 \n 只会被折叠成空格。单位由 fmt 自带,格式串里不要再写。
                let name = format!(
                    "{} · {} · {}<br/>{} · MACs {} · 片外 {} / 总 {}<br/>强度 {:.1} FLOP/B(片外)· {}",
                    o.name,
                    phase_label(phase),
                    o.compute_bits.label(),
                    crate::fmt::ms(o.ms),
                    crate::fmt::count(o.macs as f64),
                    crate::fmt::bytes_short(o.offchip_bytes as f64),
                    crate::fmt::bytes_short(o.bytes as f64),
                    o.intensity,
                    bound_zh(o.bound),
                );
                json!({
                    "value": [o.intensity, o.attained_flops],
                    "name": name,
                    "symbolSize": size,
                })
            })
            .collect();
        json!({
            "name": phase_label(phase),
            "type": "scatter",
            // 描边让重叠的气泡仍然可分辨
            "itemStyle": {
                "color": color,
                "opacity": 0.62,
                "borderColor": "#0b0d12",
                "borderWidth": 1,
            },
            "emphasis": { "focus": "series" },
            "data": data,
        })
    };

    series.push(scatter(Phase::Prefill, "#4f8ef7"));
    series.push(scatter(Phase::Decode, "#f0954f"));
    // 标题/副标题由 HTML 面板头渲染(见 subtitle()),canvas 顶部只留图例
    json!({
        "tooltip": {
            "trigger": "item",
            // 函数 formatter:原样输出 name(含 <br/>),不经字符串模板的 HTML 转义
            "formatter": "fn:nameTip",
            "confine": true,
        },
        "legend": {
            "data": legend,
            "top": 4,
        },
        "grid": { "left": 74, "right": 30, "top": 40, "bottom": 50 },
        "xAxis": {
            "type": "log",
            "logBase": 10,
            "min": lo,
            "max": hi,
            "name": "算子强度 (FLOP / 片外 Byte)",
            "nameLocation": "middle",
            "nameGap": 30,
            "axisLine": { "show": true },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
            "axisLabel": { "formatter": "fn:logAxisTick" },
        },
        "yAxis": {
            "type": "log",
            "logBase": 10,
            "min": y_lo,
            "max": y_hi,
            "name": "可达吞吐 (FLOP/s)",
            "nameLocation": "middle",
            // 轴名是旋转文字,占位宽度 ≈ 字号;nameGap 必须大于「刻度文字宽度 + 轴标签间距」,
            // 否则轴名压在刻度上(KV 图曾因此遮住「40.00」)
            "nameGap": 46,
            "axisLine": { "show": true },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
            "axisLabel": { "formatter": "fn:logAxisTick" },
        },
        "series": series,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis};

    fn report() -> analyzer::Report {
        report_tp(1)
    }

    fn report_tp(tp: u32) -> analyzer::Report {
        analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens: 2048,
                output_tokens: 256,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap()
    }

    #[test]
    fn option_has_series_and_axes() {
        let o = option(&report(), &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        assert_eq!(o["series"].as_array().unwrap().len(), 3);
        assert!(o["xAxis"]["min"].as_f64().unwrap() > 0.0);
        assert!(o["yAxis"]["min"].as_f64().unwrap() > 0.0);
        // 横轴是「片外流量」口径,轴名必须写明,否则读者会拿明细表的总字节去对
        assert!(
            o["xAxis"]["name"].as_str().unwrap().contains("片外"),
            "横轴名应注明按片外流量计: {:?}",
            o["xAxis"]["name"]
        );
        // 屋顶线 200 点,y = min(peak, x*bw)
        let sys = systems::get("H100_GPU").unwrap();
        let peak = peak_flops(&sys, Bits::Bf16);
        let bw = bw_eff(&sys);
        let s0 = &o["series"][0];
        assert_eq!(s0["data"].as_array().unwrap().len(), 200);
        let p = s0["data"].as_array().unwrap()[100].as_array().unwrap();
        let x = p[0].as_f64().unwrap();
        assert!((p[1].as_f64().unwrap() - peak.min(x * bw)).abs() < 1.0);
    }

    #[test]
    fn fp8_peak_is_2x_bf16() {
        let sys = systems::get("H100_GPU").unwrap();
        assert!((peak_flops(&sys, Bits::Fp8) / peak_flops(&sys, Bits::Bf16) - 2.0).abs() < 1e-9);
    }

    /// 轴量程贴着数据:下界只垫 AXIS_PAD,上界只乘余量再取 1-2-5。
    /// 回归:x 上界曾先 ceil 到 decade 再乘 1.15(8B/H100 下是 20K,最右点 ≈2.5K,
    /// 右边空出一整格),y 下界曾垫整整一格(100G,屋顶线只占画布上半截)。
    #[test]
    fn axis_bounds_hug_the_data() {
        let sys = systems::get("H100_GPU").unwrap();
        let o = option(&report(), &sys, Bits::Bf16);
        let x_max = o["xAxis"]["max"].as_f64().unwrap();
        let y_min = o["yAxis"]["min"].as_f64().unwrap();
        assert_eq!(x_max, 5e3, "x 上界应是不小于最右点 × 1.15 的最小 1-2-5 值");
        assert_eq!(y_min, 1e12, "y 下界应比最低点低不到一格 decade");
        // 所有可画算子都在量程内
        let r = report();
        for op in &r.per_op {
            if op.intensity > 0.0 && op.attained_flops > 0.0 {
                assert!(op.intensity <= x_max && op.attained_flops >= y_min);
            }
        }
    }

    /// 面板标题/副标题由 HTML(EChart 组件的 panel-head)渲染,不画进 canvas:
    /// canvas 里的文字字体、换行与打印换色都受 ECharts 限制,且与指标卡的排版割裂。
    #[test]
    fn option_has_no_embedded_title() {
        let o = option(&report(), &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        assert!(o.get("title").is_none(), "标题应由 HTML 面板头渲染");
    }

    /// 面板头副标题:精度 + 峰值 + 带宽;有通信算子(TP>1)时注明其不参与 roofline。
    #[test]
    fn subtitle_states_peak_and_bandwidth() {
        let sys = systems::get("H100_GPU").unwrap();
        let s1 = subtitle(&report(), &sys, Bits::Bf16);
        assert!(s1.starts_with("bf16 · "), "{s1}");
        assert!(
            s1.contains(&format!(
                "peak {:.0} TFLOP/s",
                peak_flops(&sys, Bits::Bf16) / TERA
            )),
            "{s1}"
        );
        assert!(
            s1.contains(&format!("BW {:.1} TB/s", bw_eff(&sys) / 1e12)),
            "{s1}"
        );
        assert!(!s1.contains("通信"), "TP=1 没有通信算子,不该出现注脚:{s1}");

        let r8 = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &sys,
            &Analysis {
                batch_size: 8,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 8,
                bits: Bits::Fp8,
            },
        )
        .unwrap();
        let s8 = subtitle(&r8, &sys, Bits::Fp8);
        assert!(s8.starts_with("fp8 · "), "{s8}");
        assert!(s8.ends_with("通信算子不参与 roofline"), "{s8}");
    }

    /// 纯通信算子(强度或吞吐为 0)不上 roofline —— log 轴画不了 0。
    ///
    /// 这条测试曾空转:场景用 TP=1(根本没有通信算子,循环体一次不执行),而且取算子名用的
    /// `lines()` 只认 `\n`,tooltip 改成 `<br/>` 分行后取到的是整段字符串,比较恒不相等。
    #[test]
    fn zero_intensity_ops_excluded() {
        let r = report_tp(8);
        let o = option(&r, &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        let excluded: Vec<&str> = r
            .per_op
            .iter()
            .filter(|op| op.intensity <= 0.0 || op.attained_flops <= 0.0)
            .map(|op| op.name)
            .collect();
        assert!(
            !excluded.is_empty(),
            "TP=8 应存在被排除的通信算子,否则这条测试什么都没验证"
        );
        let plotted: Vec<String> = o["series"].as_array().unwrap()[1..3]
            .iter()
            .flat_map(|s| {
                s["data"].as_array().unwrap().iter().map(|d| {
                    // name 的第一段(「 · 」之前)是算子名
                    d["name"]
                        .as_str()
                        .unwrap()
                        .split(" · ")
                        .next()
                        .unwrap()
                        .to_string()
                })
            })
            .collect();
        for ex in &excluded {
            assert!(!plotted.iter().any(|n| n == ex), "{ex} 不应被画出来");
        }
    }

    /// 回归:tooltip 文本曾是「17.4 ms ms」「5.02 GiB B」—— 格式串里的字面单位与
    /// `fmt::ms` 等格式化助手自带的单位叠加;而且用 `\n` 分行,但 ECharts 的 tooltip
    /// 容器是 `white-space:nowrap`,`\n` 不换行,整段被拉成 700px 宽的一行。
    #[test]
    fn tooltip_has_single_units_and_html_line_breaks() {
        let o = option(&report(), &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        let mut checked = 0;
        for s in &o["series"].as_array().unwrap()[1..3] {
            for d in s["data"].as_array().unwrap() {
                let name = d["name"].as_str().unwrap();
                assert!(name.contains("<br/>"), "应用 <br/> 分行: {name}");
                assert!(!name.contains('\n'), "不应含裸换行: {name}");
                for dup in [" ms ms", " µs ms", " GiB B", " MiB B", " KiB B"] {
                    assert!(!name.contains(dup), "重复单位「{dup}」: {name}");
                }
                checked += 1;
            }
        }
        assert!(checked > 0, "应至少画出一个算子");
        // ECharts 的字符串模板("{b}")会对值做 HTML 转义,<br/> 会被原样显示成文本;
        // 必须经不转义的函数 formatter(glue.js 的 nameTip)原样输出
        assert_eq!(
            o["tooltip"]["formatter"], "fn:nameTip",
            "tooltip 必须走不转义的函数 formatter"
        );
    }

    /// 坐标范围必须罩住每一个要画的点。
    ///
    /// 回归:横轴上界曾写死 1e4 且只会收窄。405B 的 FFN(片外强度 ≈1.2e4)在
    /// TP=1、长上下文下被裁到图外 —— 数值全对、气泡不见了,断言 data 的测试测不出。
    #[test]
    fn axes_cover_every_plotted_point() {
        let r = analyze(
            models::get("meta-llama/Llama-3.1-405B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens: 8192,
                output_tokens: 1024,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let o = option(&r, &systems::get("H100_GPU").unwrap(), Bits::Bf16);
        let (lo, hi) = (
            o["xAxis"]["min"].as_f64().unwrap(),
            o["xAxis"]["max"].as_f64().unwrap(),
        );
        assert!(hi > 1e4, "有强度超过 1e4 的算子时横轴必须外扩,现在是 {hi}");
        let (y_lo, y_hi) = (
            o["yAxis"]["min"].as_f64().unwrap(),
            o["yAxis"]["max"].as_f64().unwrap(),
        );
        let plottable: Vec<_> = r
            .per_op
            .iter()
            .filter(|o| o.intensity > 0.0 && o.attained_flops > 0.0)
            .collect();
        assert!(
            plottable.iter().any(|o| o.intensity > 1e4),
            "场景应包含越界的点"
        );
        for op in plottable {
            assert!(
                op.intensity >= lo && op.intensity <= hi,
                "{} 强度 {} 不在 [{lo}, {hi}]",
                op.name,
                op.intensity
            );
            assert!(
                op.attained_flops >= y_lo && op.attained_flops <= y_hi,
                "{} 吞吐 {:e} 不在 [{y_lo:e}, {y_hi:e}]",
                op.name,
                op.attained_flops
            );
        }
    }

    /// 屋顶线是上界:任何算子的可达吞吐都不得超过 min(峰值, 强度 × 片外带宽)。
    ///
    /// 回归:横轴曾按**总流量**算强度,驻留片上的激活被计入分母,
    /// prefill Logit/Attend 的点浮在斜屋顶上方 2.28×,看起来像「跑赢」了带宽。
    #[test]
    fn every_plotted_point_lies_on_or_below_the_roof() {
        // (model, system, bits, tp, batch)
        let configs: &[(&str, &str, Bits, u32, u64)] = &[
            ("meta-llama/Llama-3.1-8B", "H100_GPU", Bits::Bf16, 1, 8),
            ("meta-llama/Llama-3.1-8B", "H100_GPU", Bits::Bf16, 8, 1),
            ("Qwen/Qwen2.5-7B", "A100_80GB_GPU", Bits::Int4, 4, 32),
            ("meta-llama/Llama-3.1-70B", "Ascend910C", Bits::Bf16, 8, 1),
        ];
        for (model, system, bits, tp, batch) in configs {
            let r = analyze(
                models::get(model).unwrap(),
                &systems::get(system).unwrap(),
                &Analysis {
                    batch_size: *batch,
                    input_tokens: 4096,
                    output_tokens: 512,
                    tp: *tp,
                    bits: *bits,
                },
            )
            .unwrap();
            let sys = systems::get(system).unwrap();
            let peak = peak_flops(&sys, *bits);
            let bw = bw_eff(&sys);
            for o in r
                .per_op
                .iter()
                .filter(|o| o.intensity > 0.0 && o.attained_flops > 0.0)
            {
                let roof = peak.min(o.intensity * bw);
                assert!(
                    o.attained_flops <= roof * (1.0 + 1e-9),
                    "{model}/{system} {:?} {}: attained {:.3e} > roof {:.3e}",
                    o.phase,
                    o.name,
                    o.attained_flops,
                    roof
                );
            }
        }
    }

    #[test]
    fn mixed_precision_experts_have_their_own_roof() {
        let sys = systems::get("H100_GPU").unwrap();
        let report = analyze(
            models::get("deepseek-ai/DeepSeek-V4.1-Flash").unwrap(),
            &sys,
            &Analysis {
                batch_size: 8,
                input_tokens: 8192,
                output_tokens: 1024,
                tp: 8,
                bits: Bits::Fp8,
            },
        )
        .unwrap();
        let chart = option(&report, &sys, Bits::Fp8);
        let series = chart["series"].as_array().unwrap();
        for precision in [Bits::Fp8, Bits::Fp4] {
            let label = format!("Roofline · {}", precision.label());
            let line = series.iter().find(|s| s["name"] == label).unwrap();
            let peak = peak_flops(&sys, precision);
            for point in line["data"].as_array().unwrap() {
                let expected = peak.min(point[0].as_f64().unwrap() * bw_eff(&sys));
                assert!((point[1].as_f64().unwrap() - expected).abs() <= expected * 1e-12);
            }
            assert!(chart["yAxis"]["max"].as_f64().unwrap() > peak);
        }
        let expert = report
            .per_op
            .iter()
            .find(|op| op.name == "experts" && op.phase == Phase::Prefill)
            .unwrap();
        assert_eq!(expert.compute_bits, Bits::Fp4);
        assert!(expert.attained_flops > peak_flops(&sys, Bits::Fp8));
        assert!(
            expert.attained_flops
                <= peak_flops(&sys, Bits::Fp4).min(expert.intensity * bw_eff(&sys)) * (1.0 + 1e-9)
        );
        let scatter = series.iter().find(|s| s["name"] == "Prefill").unwrap();
        assert!(scatter["data"].as_array().unwrap().iter().any(|point| {
            point["name"]
                .as_str()
                .unwrap()
                .starts_with("experts · Prefill · fp4")
        }));
    }

    /// 屋顶平台与 Prefill 点簇不能贴着画布顶边。
    ///
    /// 回归:上界按 decade 对齐时,peak 989 TFLOP/s 配 1.00P —— 平台线正好压在顶边,
    /// 散点也挤在最上面一行,读不出「离峰值还有多远」(实测截图)。
    #[test]
    fn roof_plateau_keeps_headroom_below_the_top_edge() {
        let sys = systems::get("H100_GPU").unwrap();
        let r = report();
        for bits in [Bits::Bf16, Bits::Fp8, Bits::Int8] {
            let peak = peak_flops(&sys, bits);
            let o = option(&r, &sys, bits);
            let y_hi = o["yAxis"]["max"].as_f64().unwrap();
            assert!(
                y_hi >= peak * AXIS_HEADROOM * (1.0 - 1e-9),
                "{bits:?}:y 上界 {y_hi:e} 应 ≥ 峰值 {peak:e} × {AXIS_HEADROOM}"
            );
        }
    }

    /// 横轴上界同样留余量:最右的算子不贴右缘。
    #[test]
    fn x_axis_max_leaves_headroom_past_the_rightmost_point() {
        let sys = systems::get("H100_GPU").unwrap();
        let r = report();
        let o = option(&r, &sys, Bits::Bf16);
        let hi = o["xAxis"]["max"].as_f64().unwrap();
        let rightmost = r
            .per_op
            .iter()
            .filter(|op| op.intensity > 0.0 && op.attained_flops > 0.0)
            .map(|op| op.intensity)
            .fold(0.0f64, f64::max);
        assert!(
            hi >= rightmost * AXIS_HEADROOM * (1.0 - 1e-9),
            "x 上界 {hi} 应 ≥ 最右点 {rightmost} × {}",
            AXIS_HEADROOM
        );
    }
}
