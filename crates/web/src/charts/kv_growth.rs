//! KV 显存增长曲线 option 构造(每卡)。
//!
//! - x = 上下文长度 0 → ctx_len(约 64 个均匀点);y = 每卡需求 GiB
//! - 两条线:基底(水平;权重,混合注意力模型再加固定的 GDN 状态)、基底+KV(线性增长)
//! - 每卡 KV 随上下文线性增长,增长率 = `Report.kv_bytes / ctx_len`(每卡、含 batch、
//!   GenZ 的 ceil 分片口径),与显存卡读数**同源** —— 当前工作点 == `Report.total_bytes`
//! - 容量虚线(独立系列,图例可点)+ 超出交点后的红色 markArea("超出"注记);
//!   y 轴上界始终罩住容量线 —— 「离容量还有多远」正是这张图的读数价值
//! - 当前 (ctx_len) 工作点打标记(scatter 单点)

use super::nice_max;
use analyzer::units::GIB;
use analyzer::Report;
use serde_json::{json, Value};

/// 曲线采样点数。
const POINTS: usize = 64;

/// 每上下文每卡 KV 增长率(bytes/token)。
///
/// 直接取 `Report.kv_bytes / ctx_len`:`kv_bytes` 已经是 **TP 分片后每卡、含 batch** 的
/// 逐算子聚合值(GenZ 口径:每卡 ⌈Hkv/tp⌉ 个头),和显存卡同源。
/// 不要用 `kv_bytes_per_seq / tp` 估算 —— 那是按均分算的,TP 不整除 KV 头数时
/// (如 Qwen2.5-7B 的 Hkv=4 配 TP 8)会少算一倍。
fn kv_rate(report: &Report, ctx_len: u64) -> f64 {
    report.kv_bytes as f64 / ctx_len.max(1) as f64
}

/// 与上下文无关的每卡基底(字节):权重 + 常驻状态(混合注意力模型的 GDN 状态,纯 GQA 为 0)。
pub fn base_bytes(report: &Report) -> f64 {
    (report.weight_bytes + report.state_bytes) as f64
}

/// 水平线的图例名:混合模型写明状态段,纯 GQA 模型保持原文案。
fn base_label(report: &Report) -> &'static str {
    if report.state_bytes > 0 {
        "权重+状态"
    } else {
        "权重"
    }
}

/// 增长线的图例名(基底 + KV = 每卡总需求)。混合模型的名目已经够长
/// (「权重+状态」),再加「+KV」会折成两行压住图区(实测),改叫「总需求」。
fn total_label(report: &Report) -> &'static str {
    if report.state_bytes > 0 {
        "总需求"
    } else {
        "权重+KV"
    }
}

/// 基底 + rate·ctx = 容量 的交点 ctx*;rate 为 0(没有 KV)时无交点。
fn crossing_ctx(report: &Report, rate: f64) -> Option<f64> {
    (rate > 0.0).then(|| (report.mem_size_bytes as f64 - base_bytes(report)) / rate)
}

/// 容量状态(面板头的说明行与状态标签):`(说明, 是否超出容量)`。
///
/// 与图上的红色 markArea 用同一个交点:说明写「超出」⇔ 图上有红色区域 ⇔ 报告判 OOM。
pub fn status(report: &Report, ctx_len: u64) -> (String, bool) {
    let x_max = ctx_len.max(1) as f64;
    if base_bytes(report) > report.mem_size_bytes as f64 {
        // 基底自己就放不下:交点是负数,不能报成「ctx≈0 token 处超出」
        return (
            if report.state_bytes > 0 {
                "权重+状态已超出每卡容量".to_string()
            } else {
                "权重已超出每卡容量".to_string()
            },
            true,
        );
    }
    match crossing_ctx(report, kv_rate(report, ctx_len)) {
        Some(xc) if xc < x_max => (format!("超过容量于 ctx≈{:.0} token", xc.max(0.0)), true),
        _ => ("全区间在容量内".to_string(), false),
    }
}

/// 每卡需求(bytes)在 ctx 处的值 = 基底 + rate·ctx(kv_rate 为每 token 增长率)。
pub fn per_card_bytes(report: &Report, rate: f64, ctx: f64) -> f64 {
    base_bytes(report) + rate * ctx
}

/// 构造 KV 增长 option。ctx_len = in+out(当前工作点)。
pub fn option(report: &Report, ctx_len: u64) -> Value {
    let x_max = ctx_len.max(1) as f64;
    let weight_gib = base_bytes(report) / GIB;
    let cap_gib = report.mem_size_bytes as f64 / GIB;
    let rate = kv_rate(report, ctx_len);

    let xs: Vec<f64> = (0..POINTS)
        .map(|i| x_max * i as f64 / (POINTS - 1) as f64)
        .collect();
    let kv_line: Vec<Value> = xs
        .iter()
        .map(|&x| json!([x, per_card_bytes(report, rate, x) / GIB]))
        .collect();
    let weight_line: Vec<Value> = xs.iter().map(|&x| json!([x, weight_gib])).collect();

    // 交点 ctx*:base + kv_rate·ctx = cap(说明文案见 status(),同一交点)
    let x_cross = crossing_ctx(report, rate);

    // 横轴延伸到整刻度,红色区域一直铺到轴末端。多放的 8% 是给「当前工作点」
    // 那个居中标签留的位置:x_max 恰好等于整刻度时(如 ctx=2500),散点贴着右缘,
    // 标签一半在画布外(实测被裁)。
    let x_axis_max = nice_max(x_max * 1.08);
    // y 上界:曲线末点 / 容量 / 权重取大,放 10% 余量后再取整刻度 —— 容量线永远在图内。
    // 不取整刻度时上界是 88.00 这种数,和 80.00 刻度挤在一起(实测),读起来像两个刻度。
    let y_top = nice_max(
        (per_card_bytes(report, rate, x_max) / GIB)
            .max(cap_gib)
            .max(weight_gib)
            * 1.1,
    );
    let mark_area = match x_cross {
        Some(xc) if xc < x_max => json!([[
            { "xAxis": xc.max(0.0), "yAxis": 0.0 },
            { "xAxis": x_axis_max, "yAxis": y_top },
        ]]),
        _ => json!([]),
    };

    let cur_y = per_card_bytes(report, rate, x_max) / GIB;

    // 标题/状态由 HTML 面板头渲染(见 status()),canvas 顶部只留图例
    json!({
        "tooltip": {
            "trigger": "item",
            "confine": true,
            "valueFormatter": "fn:comma2",
        },
        "legend": { "top": 4, "data": [base_label(report), total_label(report), "容量", "当前工作点"] },
        "grid": { "left": 78, "right": 24, "top": 40, "bottom": 44 },
        "xAxis": {
            "type": "value",
            "min": 0.0,
            "max": x_axis_max,
            "name": "上下文长度 (token)",
            "nameLocation": "middle",
            "nameGap": 28,
            "axisLine": { "show": true },
            "splitLine": { "show": false },
            "axisLabel": { "formatter": "fn:commaTick" },
        },
        "yAxis": {
            "type": "value",
            "min": 0.0,
            "max": y_top,
            "name": "显存 (GiB)",
            "nameLocation": "middle",
            // 轴名是旋转文字,占位宽度 ≈ 字号;nameGap 必须大于「刻度文字宽度 + 轴标签间距」。
            // 38 时轴名压住「40.00」刻度(实测),窄面板里尤其明显。
            "nameGap": 50,
            "axisLabel": { "formatter": "fn:numTick" },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
        },
        "series": [
            {
                "name": base_label(report),
                "type": "line",
                "data": weight_line,
                "symbol": "none",
                "lineStyle": { "color": "#4f8ef7", "width": 2 },
                "itemStyle": { "color": "#4f8ef7" },
                "tooltip": { "valueFormatter": "fn:comma2" },
                "z": 2,
            },
            {
                "name": total_label(report),
                "type": "line",
                "data": kv_line,
                "symbol": "none",
                "lineStyle": { "color": "#f0954f", "width": 2 },
                "itemStyle": { "color": "#f0954f" },
                "tooltip": { "valueFormatter": "fn:comma2" },
                "z": 2,
                "markArea": {
                    "silent": true,
                    "itemStyle": { "color": "rgba(239,83,80,0.14)" },
                    "label": {
                        "formatter": "超出",
                        "position": "insideTopRight",
                        "color": "#ef5350",
                        "fontSize": 10,
                    },
                    "data": mark_area,
                },
            },
            {
                "name": "当前工作点",
                "type": "scatter",
                "data": [[x_max, cur_y]],
                "symbolSize": 10,
                "itemStyle": { "color": "#f0954f", "borderColor": "#fff", "borderWidth": 1 },
                // 工作点数值直接标出来,不必悬停;颜色不写死,跟随主题(打印时自动换深色)
                "label": {
                    "show": true,
                    "position": "top",
                    "distance": 6,
                    "formatter": format!("{:.1} GiB", cur_y),
                },
                "tooltip": {
                    "formatter": "fn:kvCurTip",
                },
                "z": 3,
            },
            // 容量线是独立系列(而非挂在权重+KV 上的 markLine):图例项才有对应的系列,
            // 点击可以单独开关。不再在线尾标数值 —— 标在轴末端会被右缘裁掉,
            // 而虚线正好落在「80.00」刻度上,图标(红色虚线)已说明它是容量。
            {
                "name": "容量",
                "type": "line",
                "data": [[0.0, cap_gib], [x_axis_max, cap_gib]],
                "symbol": "none",
                "silent": true,
                "lineStyle": { "color": "#ef5350", "type": "dashed", "width": 2 },
                "itemStyle": { "color": "#ef5350" },
                "z": 1,
            },
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};

    fn case(tp: u32) -> (analyzer::Report, u64) {
        let (batch, input_tokens, output_tokens) = (8, 2048, 256);
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens,
                output_tokens,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        (r, input_tokens + output_tokens)
    }

    #[test]
    fn current_point_matches_total_bytes_tp1() {
        let (r, ctx) = case(1);
        // tp=1:每卡 KV = 每 token 字节·batch·ctx,与逐算子聚合精确一致
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "{cur} vs {}",
            r.total_bytes
        );
    }

    #[test]
    fn current_point_matches_total_bytes_tp8() {
        let (r, ctx) = case(8);
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        // Hkv=8 被 TP 8 整除:精确一致(1e-9 相对误差以内)
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "{cur} vs {}",
            r.total_bytes
        );
    }

    /// 回归:每卡 KV 速率曾按「每序列 KV ÷ tp」均分估算。
    ///
    /// TP 不整除 KV 头数时,GenZ 口径是每卡 ⌈Hkv/tp⌉ 个头 —— Qwen2.5-7B(Hkv=4)
    /// 在 TP 8 下每卡留 1 个头,是均分值的 2 倍。曲线的「当前工作点」因此只有
    /// 显存卡读数的 59%,「超过容量于 ctx≈…」的交点也差 2 倍。
    /// 曲线必须和显存卡同源:工作点 == report.total_bytes。
    #[test]
    fn current_point_is_exact_when_tp_does_not_divide_kv_heads() {
        let (batch, input_tokens, output_tokens, tp) = (64u64, 8192u64, 1024u64, 8u32);
        let r = analyze(
            models::get("Qwen/Qwen2.5-7B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens,
                output_tokens,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let ctx = input_tokens + output_tokens;
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        assert!(
            (cur - r.total_bytes as f64).abs() / (r.total_bytes as f64) < 1e-9,
            "曲线工作点 {cur} B vs 显存卡 {} B({:.1}%)",
            r.total_bytes,
            cur / r.total_bytes as f64 * 100.0
        );
        // 上一条断言对任何 kv_bytes 都成立(kv_rate 就取自它),只区分得出旧公式;
        // 这里再钉住 kv_bytes **本身**的 ceil 分片口径(独立闭式,不经过 kv_rate):
        // Qwen2.5-7B:L=28、Hkv=4、Dq=128,TP 8 下每卡 ⌈4/8⌉ 个头。
        let per_card_kv_heads: u64 = 1;
        assert_eq!(
            r.kv_bytes,
            2 * 28 * per_card_kv_heads * 128 * ctx * 2 * batch
        );
        // 对照:按「每序列 KV × batch ÷ tp」均分估算只有真实值的一半
        let even_split = r.kv_bytes_per_seq as f64 * batch as f64 / tp as f64;
        assert!(
            (r.kv_bytes as f64 - 2.0 * even_split).abs() < 1.0,
            "ceil 分片应为均分值的 2 倍:{} vs even={even_split}",
            r.kv_bytes
        );
        // 超容量的交点与 fits_in_memory 也必须自洽:曲线末点超容量 ⇔ 报告判 OOM
        let o = option(&r, ctx);
        let overflows = r.total_bytes > r.mem_size_bytes;
        assert_eq!(
            !o["series"][1]["markArea"]["data"]
                .as_array()
                .unwrap()
                .is_empty(),
            overflows,
            "markArea 与 fits_in_memory 不一致"
        );
    }

    #[test]
    fn option_series_and_points() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        let series = o["series"].as_array().unwrap();
        // 权重 / 权重+KV / 当前工作点 / 容量
        assert_eq!(series.len(), 4);
        assert_eq!(series[0]["data"].as_array().unwrap().len(), POINTS);
        assert_eq!(series[1]["data"].as_array().unwrap().len(), POINTS);
        // 当前工作点单点,且等于曲线末点
        let cur = series[2]["data"][0].as_array().unwrap();
        let last = series[1]["data"][POINTS - 1].as_array().unwrap();
        assert_eq!(cur[0].as_f64().unwrap(), ctx as f64);
        assert!((cur[1].as_f64().unwrap() - last[1].as_f64().unwrap()).abs() < 1e-9);
        // 基底水平线(纯 GQA 模型 = 权重)
        for p in series[0]["data"].as_array().unwrap() {
            assert!((p[1].as_f64().unwrap() - r.weight_bytes as f64 / GIB).abs() < 1e-9);
        }
        assert_eq!(series[0]["name"], "权重");
        assert_eq!(series[1]["name"], "权重+KV");
    }

    #[test]
    fn large_out_marks_overflow_area() {
        // H100 80GiB、8B 权重 ~15GiB:batch=8、ctx 足够大时超容量 → markArea 非空
        // (输入/输出取 analyzer 的规模上限,仍足以撑爆 80GiB)
        let (input_tokens, output_tokens) = (65_536, 65_536);
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 8,
                input_tokens,
                output_tokens,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let o = option(&r, input_tokens + output_tokens);
        let area = o["series"][1]["markArea"]["data"].as_array().unwrap();
        assert!(!area.is_empty(), "应有超出区域");
        assert!(!r.fits_in_memory);
    }

    #[test]
    fn small_case_no_overflow_area() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        let area = o["series"][1]["markArea"]["data"].as_array().unwrap();
        assert!(area.is_empty());
    }

    /// 容量线必须始终可见:y 轴上界不小于容量。
    ///
    /// 回归:yAxis 曾只设 min,量程按曲线数据自适应到 ~18 GiB,而容量线挂在 80 GiB ——
    /// 恰恰在「放得下」的正常情形下整条跑到图外,而「离容量还有多远」正是这张图的读数价值。
    #[test]
    fn y_axis_always_covers_capacity() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        let cap = r.mem_size_bytes as f64 / GIB;
        let max = o["yAxis"]["max"].as_f64().expect("yAxis 应显式设 max");
        assert!(max >= cap, "y 轴上界 {max} 应不小于容量 {cap}");
    }

    /// y 上界取整刻度:不取整时是 88.00,和容量线压着的 80.00 刻度挤在一起(实测)。
    #[test]
    fn y_axis_max_is_a_whole_tick() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        // 容量 80 GiB、曲线末点 ~17 GiB:放 10% 余量后是 88,取整刻度 → 100
        assert_eq!(o["yAxis"]["max"].as_f64().unwrap(), 100.0);
    }

    /// 权重单独就超过每卡容量时(70B 放在单卡 H100 上),KV 还没开始涨就已经放不下。
    ///
    /// 回归:交点 (容量 − 权重) ÷ 速率 是负数,被 `max(0.0)` 截断后文案成了
    /// 「超过容量于 ctx≈0 token」—— 读起来像「上下文为 0 就超了」,其实与 KV 无关。
    #[test]
    fn weights_alone_over_capacity_have_their_own_note() {
        let r = analyze(
            models::get("meta-llama/Llama-3.1-70B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        assert!(r.weight_bytes > r.mem_size_bytes);
        let (text, over) = status(&r, 2048 + 256);
        assert!(over, "权重已超容量,状态必须是「超出」");
        assert_eq!(text, "权重已超出每卡容量");
        // 图上的红色区域与之一致:整个 x 范围都超
        let o = option(&r, 2048 + 256);
        assert!(!o["series"][1]["markArea"]["data"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    /// 图例的每一项都要有同名系列。
    ///
    /// 回归:图例里的「容量」曾是孤儿项(图例有、系列无):渲染成灰显,点了没反应,
    /// 读者会以为容量线被关掉了。
    #[test]
    fn every_legend_item_has_a_series() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        let names: Vec<&str> = o["series"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["name"].as_str().unwrap())
            .collect();
        for item in o["legend"]["data"].as_array().unwrap() {
            let item = item.as_str().unwrap();
            assert!(names.contains(&item), "图例项「{item}」没有同名系列");
        }
    }

    /// 横轴上界取「整刻度」:工作点 2304 时在 2,000 旁边再挤一个「2,304」很难读。
    #[test]
    fn x_axis_max_is_a_nice_number() {
        assert_eq!(nice_max(2304.0), 2500.0);
        assert_eq!(nice_max(4096.0), 5000.0);
        assert_eq!(nice_max(320.0), 400.0);
        assert_eq!(nice_max(1.0), 1.0); // ctx_len 的最小值
        let o = option(&case(1).0, 2304);
        assert_eq!(o["xAxis"]["max"].as_f64().unwrap(), 2500.0);
    }

    /// 面板标题/状态由 HTML 渲染(EChart 组件的 panel-head),option 不内嵌 title。
    #[test]
    fn option_has_no_embedded_title() {
        let (r, ctx) = case(1);
        let o = option(&r, ctx);
        assert!(o.get("title").is_none(), "标题应由 HTML 面板头渲染");
    }

    /// 容量状态(面板头右侧的状态标签 + 说明行)。
    ///
    /// 文案说「超出」⇔ 图上有红色 markArea ⇔ 报告判 OOM,三者必须同一步调;
    /// 交点 ctx* 是 (容量 − 权重) ÷ 每 token KV,用独立闭式钉住。
    #[test]
    fn status_agrees_with_mark_area_and_reports_crossing() {
        let (r, ctx) = case(1);
        let (text, over) = status(&r, ctx);
        assert!(!over, "默认配置远在容量内:{text}");
        assert_eq!(text, "全区间在容量内");

        // 8B/H100、b=8、72K 上下文:每 token 每序列 KV = 128 KiB,
        // 8 × 73728 × 128 KiB ≈ 73.5 GiB,加权重 ≈ 15 GiB,越过 80 GiB
        let (batch, input_tokens, output_tokens) = (8u64, 65_536u64, 8192u64);
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens,
                output_tokens,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let ctx = input_tokens + output_tokens;
        let (text, over) = status(&r, ctx);
        assert!(over, "{text}");
        assert!(!r.fits_in_memory, "状态说超出时报告必须判 OOM");
        // 闭式:Llama-3.1-8B 每 token 每序列 KV = 2 × 32 层 × 8 头 × 128 × 2 B
        let kv_per_token = 2u64 * 32 * 8 * 128 * 2 * batch;
        let expect = (r.mem_size_bytes - r.weight_bytes) as f64 / kv_per_token as f64;
        assert!(
            text.contains(&format!("ctx≈{expect:.0} token")),
            "交点文案应给出闭式值 {expect:.0}:{text}"
        );
    }

    /// 混合注意力模型(Qwen3.8-27B):基底 = 权重 + 固定状态,图例写明状态段;
    /// 工作点仍与显存卡同源(== total_bytes),KV 的斜率只来自 16 个全注意力层。
    #[test]
    fn hybrid_model_base_includes_state() {
        let (batch, input_tokens, output_tokens) = (8u64, 32768u64, 1024u64);
        let r = analyze(
            models::get("Qwen/Qwen3.8-27B").unwrap(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens,
                output_tokens,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        assert!(r.state_bytes > 0);
        let ctx = input_tokens + output_tokens;
        // 基底 = 权重 + 状态;工作点 == total_bytes(含状态)
        assert_eq!(base_bytes(&r), (r.weight_bytes + r.state_bytes) as f64);
        let cur = per_card_bytes(&r, kv_rate(&r, ctx), ctx as f64);
        let rel_gap = (cur - r.total_bytes as f64).abs() / r.total_bytes as f64;
        assert!(rel_gap < 1e-9);
        let o = option(&r, ctx);
        let series = o["series"].as_array().unwrap();
        assert_eq!(series[0]["name"], "权重+状态");
        assert_eq!(series[1]["name"], "总需求");
        for p in series[0]["data"].as_array().unwrap() {
            assert!(((p[1].as_f64().unwrap() - base_bytes(&r) / GIB).abs()) < 1e-9);
        }
        // 图例每一项仍有同名系列
        let names: Vec<&str> = series.iter().map(|s| s["name"].as_str().unwrap()).collect();
        for item in o["legend"]["data"].as_array().unwrap() {
            assert!(names.contains(&item.as_str().unwrap()));
        }
        // 33K 上下文 × 8 序列:KV 2.1 GiB,远在容量内
        let (text, over) = status(&r, ctx);
        assert!(!over, "{text}");
        assert_eq!(text, "全区间在容量内");
        // 斜率:每 token 每卡 KV = 64 KiB × batch(全算 64 层会是 4 倍)
        let rate_gap = (kv_rate(&r, ctx) - 65_536.0 * batch as f64).abs();
        assert!(rate_gap < 1e-6);
    }

    /// 混合模型的「基底已超容量」文案写明状态段。
    #[test]
    fn hybrid_weights_over_capacity_note() {
        let r = analyze(
            models::get("Qwen/Qwen3.8-27B").unwrap(),
            &systems::get("A100_40GB_GPU").unwrap(),
            &Analysis {
                batch_size: 4,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        assert!(base_bytes(&r) > r.mem_size_bytes as f64);
        let (text, over) = status(&r, 2304);
        assert!(over);
        assert_eq!(text, "权重+状态已超出每卡容量");
    }
}
