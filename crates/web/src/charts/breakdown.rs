//! 逐算子耗时分解(堆叠柱状图)option 构造。
//!
//! - 两根柱:Prefill 总 ms / Decode 总 ms,每根按类别分色堆叠
//! - 类别来自 `analyzer::OpStat::category` —— analyzer 在算子构造时标注一次,
//!   展示层直接消费,不再按算子名猜(旧实现靠名字匹配,新增算子会静默掉进兜底组)
//! - y 轴线性 + 千分位刻度(glue.js `fn:commaTick`);tooltip 为
//!   `fn:brkTip`(各类 ms 与占柱内百分比)

use super::nice_max;
use analyzer::{OpCategory, Report};
use serde_json::{json, Value};

/// 类别顺序即堆叠顺序与图例顺序。
/// 色板与 style.css 变量保持同一视觉体系(深色主题)。
pub const CATEGORIES: &[(OpCategory, &str)] = &[
    (OpCategory::Embedding, "#9d86c9"),
    (OpCategory::QKVO, "#4f8ef7"),
    (OpCategory::Attention, "#3aa89b"),
    (OpCategory::FFN, "#d4b25e"),
    (OpCategory::Comm, "#ef5350"),
    (OpCategory::Residual, "#a3b18a"),
];

// 编译期提醒:`OpCategory` 新增变体时,这个 match 不再穷尽、编译失败 —— 改到这里的时候
// 顺手把上面的 CATEGORIES 也补一行。它只保证「会被提醒」,不保证 CATEGORIES 一定被补上;
// 真漏了的话由 `stacks()` 的 expect 在运行时报错,单测 every_op_has_a_known_category 兜底。
const _: () = match OpCategory::Embedding {
    OpCategory::Embedding => (),
    OpCategory::QKVO => (),
    OpCategory::Attention => (),
    OpCategory::FFN => (),
    OpCategory::Comm => (),
    OpCategory::Residual => (),
};

/// 图例只列这份报告里出现过的类别:没有通信算子(TP=1)或没有门控残差时,
/// 对应的图例项点了没有反应,读者会以为它被关掉了(与「容量」孤儿项同一类问题)。
fn legend_categories(report: &Report) -> Vec<&'static str> {
    CATEGORIES
        .iter()
        .filter(|(c, _)| report.per_op.iter().any(|o| o.category == *c))
        .map(|(c, _)| c.label())
        .collect()
}

fn category_color(cat: OpCategory) -> &'static str {
    CATEGORIES
        .iter()
        .find(|(c, _)| *c == cat)
        .map(|(_, col)| *col)
        .unwrap_or("#8d97a9")
}

/// 面板头副标题(HTML 渲染,不画进 canvas)。
pub const SUBTITLE: &str = "双面板独立量程 · 段内标注为各类占比";

/// 柱宽上限(px):单类目面板默认按带宽的七成画柱,整幅图只剩两块巨大的色块。
const BAR_MAX_WIDTH: u32 = 140;

/// 段内百分比标签的最小占比。低于它不标:10px 的字塞进几像素高的段里会糊成一团,
/// 而悬停 tooltip 仍然给出精确值。
const LABEL_MIN_SHARE: f64 = 0.06;

/// y 轴上界相对柱高的余量系数:柱顶的「合计」标注要落在最高刻度线之下,
/// 否则标注正好压在刻度线上,像被网格线划穿(实测 284 ms 压在 300 上)。
const Y_HEADROOM: f64 = 1.1;

/// 面板 col 的 stack id。每个面板独占一个 —— 共用会让两个面板的段叠成一根柱。
fn stack_id(col: usize) -> String {
    format!("panel{col}")
}

/// Prefill=0、Decode=1 两根柱;返回每类别 [prefill_ms, decode_ms]。
fn stacks(report: &Report) -> Vec<(OpCategory, [f64; 2])> {
    use analyzer::analyze::Phase;
    let mut acc: Vec<(OpCategory, [f64; 2])> =
        CATEGORIES.iter().map(|(c, _)| (*c, [0.0; 2])).collect();
    for op in &report.per_op {
        let i = acc
            .iter()
            .position(|(c, _)| *c == op.category)
            .expect("OpStat::category 必在 CATEGORIES 内");
        let col = match op.phase {
            Phase::Prefill => 0,
            Phase::Decode => 1,
        };
        acc[i].1[col] += op.ms;
    }
    acc
}

/// 构造 breakdown option。
///
/// 双面板独立量程:Prefill(整段)与 Decode(单步)耗时量级可差数十倍,
/// 共用量程会把 Decode 的类别结构压成一条线;两个 grid 各自 y 轴,
/// 每面板顶部用透明伪系列标注总量。
pub fn option(report: &Report) -> Value {
    let data = stacks(report);
    let col_totals = data
        .iter()
        .fold([0.0f64; 2], |acc, (_, v)| [acc[0] + v[0], acc[1] + v[1]]);
    const PHASES: [&str; 2] = ["Prefill · 整段", "Decode · 单步"];
    let mut series: Vec<Value> = Vec::with_capacity(CATEGORIES.len() * 2 + 2);
    for (cat, v) in &data {
        for (col, value) in v.iter().enumerate() {
            // 段内标签:占比够大才标(占比在 Rust 侧算好写进 item,
            // 不用跨语言 formatter —— tooltip 的 fn:brkTip 仍给精确值)
            let share = if col_totals[col] > 0.0 {
                value / col_totals[col]
            } else {
                0.0
            };
            let item = if share >= LABEL_MIN_SHARE {
                json!({
                    "value": value,
                    "label": {
                        "show": true,
                        "position": "inside",
                        "formatter": format!("{:.0}%", share * 100.0),
                        // 段内是亮色块,字用近黑;打印主题下段色不变,同样成立
                        "color": "#0b0d12",
                        "fontSize": 10,
                        "fontWeight": 500,
                    },
                })
            } else {
                json!(value)
            };
            series.push(json!({
                "name": cat.label(),
                "type": "bar",
                // stack id 必须按面板区分。ECharts 按「stack id + 类目索引」堆叠,
                // 与系列挂在哪个 x 轴无关:两个面板的类目索引同为 0,共用一个 id
                // 会把 Decode 的段叠到 Prefill 的值之上(悬空碎条、量程不独立)。
                "stack": stack_id(col),
                "xAxisIndex": col,
                "yAxisIndex": col,
                "barMaxWidth": BAR_MAX_WIDTH,
                // 不设 barMinHeight:它对 0 值也生效,TP=1 时会给恰好为 0 的
                // 「通信」画出一条细线,图例却把它算作通信耗时。
                "emphasis": { "focus": "series" },
                "itemStyle": { "color": category_color(*cat) },
                "data": [item],
            }));
        }
    }
    // 每面板一个透明"合计"伪系列:只在柱顶标注该相位总耗时。
    // 与本面板的类别系列同 stack,才会被顶到该面板堆叠柱的柱顶。
    for (col, total) in col_totals.iter().enumerate() {
        series.push(json!({
            "name": "合计",
            "type": "bar",
            "stack": stack_id(col),
            "xAxisIndex": col,
            "yAxisIndex": col,
            "barGap": "-100%",
            "itemStyle": { "color": "transparent" },
            "tooltip": { "show": false },
            // 底色走 theme: 令牌:canvas 里的字与底色 CSS 管不到,写死深色值的话
            // 打印(白底)时会在标注处留下一块黑斑。glue.js 按当前主题替换。
            // 文字色同理:默认继承系列的透明色,实际渲染出来是一段灰字(实测),
            // 合计是这一栏最该被看到的数,必须用正文色。
            "data": [{ "value": 0, "label": { "show": true, "position": "top", "distance": 6,
                "formatter": crate::fmt::ms(*total),
                "color": "theme:text",
                "backgroundColor": "theme:panel",
                "padding": [2, 5],
                "borderRadius": 3 } }],
        }));
    }
    let y_axis = |col: usize| {
        // 上界取整刻度并留余量:柱顶的合计标注落在最高刻度线之下,不被网格线划穿
        let max = (col_totals[col] > 0.0).then(|| nice_max(col_totals[col] * Y_HEADROOM));
        json!({
            "type": "value",
            "gridIndex": col,
            "name": if col == 0 { "耗时 (ms)" } else { "" },
            "nameLocation": "middle",
            "nameGap": 46,
            "max": max,
            "axisLabel": { "formatter": "fn:commaTick" },
            "splitLine": { "show": true, "lineStyle": { "type": "dashed", "opacity": 0.3 } },
        })
    };
    // 标题/副标题由 HTML 面板头渲染(见 SUBTITLE),canvas 顶部只留图例
    json!({
        "tooltip": {
            "trigger": "axis",
            "formatter": "fn:brkTip",
            "confine": true,
        },
        "legend": { "top": 4, "data": legend_categories(report) },
        "grid": [
            { "left": 72, "width": "36%", "top": 44, "bottom": 36 },
            { "left": "57%", "width": "36%", "top": 44, "bottom": 36 },
        ],
        "xAxis": PHASES.iter().enumerate().map(|(col, p)| json!({
            "type": "category",
            "data": [p],
            "gridIndex": col,
            "axisLine": { "show": true },
            // 单类目面板:两端boundary 刻度只是两个孤零零的「+」,不携带信息
            "axisTick": { "show": false },
        })).collect::<Vec<_>>(),
        "yAxis": [y_axis(0), y_axis(1)],
        "series": series,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};

    fn report(tp: u32) -> analyzer::Report {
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

    /// `data[0]` 可能是裸数值(占比 < 6%、不标标签的段)或带 label 的对象。
    fn item_value(s: &Value) -> f64 {
        let d = &s["data"][0];
        d.get("value")
            .and_then(Value::as_f64)
            .or_else(|| d.as_f64())
            .expect("data[0] 应是数值或带 value 的对象")
    }

    /// 类别由 analyzer 标注,每个算子都必须落在已定义的类别里 ——
    /// 不存在「其他」兜底组,新增算子必须显式归类。
    #[test]
    fn every_op_has_a_known_category() {
        let r = report(1);
        assert!(!r.per_op.is_empty());
        for op in &r.per_op {
            assert!(
                CATEGORIES.iter().any(|(c, _)| *c == op.category),
                "{} 的类别 {:?} 不在类别表",
                op.name,
                op.category
            );
        }
        // 具体归类抽查
        let cat = |name: &str| r.per_op.iter().find(|o| o.name == name).unwrap().category;
        assert_eq!(cat("Embedding"), OpCategory::Embedding);
        assert_eq!(cat("Head"), OpCategory::Embedding);
        assert_eq!(cat("QKV"), OpCategory::QKVO);
        assert_eq!(cat("OutProj"), OpCategory::QKVO);
        assert_eq!(cat("Logit"), OpCategory::Attention);
        assert_eq!(cat("Attend"), OpCategory::Attention);
        assert_eq!(cat("up+gate"), OpCategory::FFN);
        assert_eq!(cat("down"), OpCategory::FFN);
    }

    #[test]
    fn category_labels_are_distinct() {
        let labels: Vec<&str> = CATEGORIES.iter().map(|(c, _)| c.label()).collect();
        let mut uniq = labels.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(labels.len(), uniq.len(), "类别标签必须唯一");
    }

    #[test]
    fn stack_totals_match_phase_sums() {
        let r = report(8);
        let o = option(&r);
        let series = o["series"].as_array().unwrap();
        // 5 类别 × 2 面板 + 2 个透明"合计"伪系列(每面板一个)
        assert_eq!(series.len(), CATEGORIES.len() * 2 + 2);
        let mut prefill = 0.0;
        let mut decode = 0.0;
        use analyzer::analyze::Phase;
        for op in &r.per_op {
            match op.phase {
                Phase::Prefill => prefill += op.ms,
                Phase::Decode => decode += op.ms,
            }
        }
        // 按面板(gridIndex)分组求和
        let sum_grid = |grid: usize| -> f64 {
            series
                .iter()
                .filter(|s| {
                    s["name"].as_str().unwrap() != "合计"
                        && s["xAxisIndex"].as_u64().unwrap() as usize == grid
                })
                .map(item_value)
                .sum()
        };
        assert!((sum_grid(0) - prefill).abs() < 1e-6);
        assert!((sum_grid(1) - decode).abs() < 1e-6);
        // tp=8:通信类别在 prefill 面板有量
        let comm_prefill: f64 = series
            .iter()
            .filter(|s| {
                s["name"].as_str().unwrap() == OpCategory::Comm.label()
                    && s["xAxisIndex"].as_u64().unwrap() == 0
            })
            .map(item_value)
            .sum();
        assert!(comm_prefill > 0.0);
        // 合计伪系列:透明、不出现在图例
        for s in series
            .iter()
            .filter(|s| s["name"].as_str().unwrap() == "合计")
        {
            assert_eq!(s["itemStyle"]["color"].as_str().unwrap(), "transparent");
        }
        assert!(o["legend"]["data"]
            .as_array()
            .unwrap()
            .iter()
            .all(|d| d.as_str().unwrap() != "合计"));
    }

    /// 图例只列这份报告里出现过的类别:TP=1 没有通信算子就不列「通信」;
    /// 门控残差(Residual)只在 Qwen4 这类模型里出现。
    #[test]
    fn legend_lists_only_present_categories() {
        let legend = |r: &Report| -> Vec<String> {
            option(r)["legend"]["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_str().unwrap().to_string())
                .collect()
        };
        assert_eq!(
            legend(&report(1)),
            ["Embedding", "QKVO", "Attention", "FFN"]
        );
        assert_eq!(
            legend(&report(8)),
            ["Embedding", "QKVO", "Attention", "FFN", "通信"]
        );
        let qwen4 = analyze(
            models::get("Qwen/Qwen4-35B-A3B").unwrap(),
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
        assert_eq!(
            legend(&qwen4),
            ["Embedding", "QKVO", "Attention", "FFN", "Residual"]
        );
        // 系列仍然按全部类别生成(含 0 值的通信),只是不进图例
        let o = option(&qwen4);
        assert_eq!(
            o["series"].as_array().unwrap().len(),
            CATEGORIES.len() * 2 + 2
        );
    }

    #[test]
    fn tp1_has_no_comm_stack() {
        let r = report(1);
        let o = option(&r);
        let series = o["series"].as_array().unwrap();
        // tp=1 无 Sync 算子 → 通信类别两个面板均为 0
        for s in series
            .iter()
            .filter(|s| s["name"].as_str().unwrap() == OpCategory::Comm.label())
        {
            assert_eq!(item_value(s), 0.0);
        }
    }

    /// 回归:两个面板的系列曾共用同一个 stack id。
    ///
    /// ECharts 按「stack id + 类目索引」堆叠,与系列挂在哪个 x 轴无关 ——
    /// 两个面板的类目索引同为 0,于是 Decode 的段被叠到 Prefill 的值之上
    /// (底边 34.76 / 79.59 / 98.12 / 285.5 ms,互不相连),y 轴量程也变成
    /// 两面板之和,「双面板独立量程」整个失效。数值全对,错的只是布局,
    /// 所以只校验 data 的测试测不出来。
    #[test]
    fn series_on_different_panels_never_share_a_stack_id() {
        let o = option(&report(8));
        let mut panel_of_stack: std::collections::HashMap<&str, u64> =
            std::collections::HashMap::new();
        for s in o["series"].as_array().unwrap() {
            let stack = s["stack"].as_str().expect("堆叠柱系列必须带 stack");
            let panel = s["xAxisIndex"].as_u64().unwrap();
            let owner = panel_of_stack.entry(stack).or_insert(panel);
            assert_eq!(*owner, panel, "stack id「{stack}」被两个面板共用");
        }
        assert_eq!(panel_of_stack.len(), 2, "两个面板各一个 stack id");
    }

    /// 面板标题/副标题由 HTML(EChart 组件的 panel-head)渲染,option 不内嵌 title。
    #[test]
    fn option_has_no_embedded_title() {
        let o = option(&report(1));
        assert!(o.get("title").is_none(), "标题应由 HTML 面板头渲染");
    }

    /// 回归:通信耗时恰为 0(tp=1)时,`barMinHeight` 仍把 0 值画成一条 2px 红线,
    /// 图例却说那是「通信」;叠在柱顶的合计标注正好被这条线划过。
    #[test]
    fn zero_value_segments_are_not_forced_visible() {
        let o = option(&report(1));
        for s in o["series"].as_array().unwrap() {
            assert!(
                s.get("barMinHeight").is_none(),
                "{} 不应设置 barMinHeight",
                s["name"].as_str().unwrap()
            );
        }
    }

    /// 段内百分比标签:占比 ≥ 6% 才标,文字是四舍五入的整数百分比。
    ///
    /// 回归风险:标签若交给 ECharts 自己算(series 级 formatter),跨语言契约多一处;
    /// 这里在 Rust 侧算好写进 item,单测能直接钉住「标了谁、标的是什么」。
    #[test]
    fn in_segment_labels_only_for_large_shares() {
        let r = report(8);
        let o = option(&r);
        // 面板合计:与 stack_totals_match_phase_sums 同一口径
        let mut totals = [0.0f64; 2];
        for s in o["series"].as_array().unwrap() {
            if s["name"].as_str().unwrap() == "合计" {
                continue;
            }
            totals[s["xAxisIndex"].as_u64().unwrap() as usize] += item_value(s);
        }
        let mut labelled = 0;
        for s in o["series"].as_array().unwrap() {
            if s["name"].as_str().unwrap() == "合计" {
                continue;
            }
            let col = s["xAxisIndex"].as_u64().unwrap() as usize;
            let share = item_value(s) / totals[col];
            let item = &s["data"][0];
            match item.get("label") {
                Some(label) => {
                    labelled += 1;
                    assert!(share >= LABEL_MIN_SHARE, "占比 {share:.4} 不该标标签");
                    assert_eq!(
                        label["formatter"].as_str().unwrap(),
                        format!("{:.0}%", share * 100.0),
                        "标签文字应是四舍五入的百分比"
                    );
                    assert_eq!(label["position"].as_str().unwrap(), "inside");
                }
                None => assert!(share < LABEL_MIN_SHARE, "占比 {share:.4} 应该标标签"),
            }
        }
        assert!(labelled > 0, "默认场景应有带标签的段");
    }

    /// 柱顶合计标注不能压在最高刻度线上:y 上界 ≥ 合计 × 余量系数。
    ///
    /// 回归:量程自适应时 Prefill 面板上界正好是 300,柱高 284 ——
    /// 柱顶的「284 ms」与 300 刻度线齐平,像被网格线划穿(实测截图)。
    #[test]
    fn y_axis_max_leaves_headroom_above_the_bar() {
        let o = option(&report(1));
        let series = o["series"].as_array().unwrap();
        for col in 0..2usize {
            let total: f64 = series
                .iter()
                .filter(|s| {
                    s["name"].as_str().unwrap() != "合计"
                        && s["xAxisIndex"].as_u64().unwrap() as usize == col
                })
                .map(item_value)
                .sum();
            let max = o["yAxis"][col]["max"]
                .as_f64()
                .expect("有量的面板必须显式设 y 上界");
            assert!(
                max >= total * Y_HEADROOM * (1.0 - 1e-9),
                "面板 {col}:y 上界 {max} 应 ≥ 合计 {total} × {Y_HEADROOM}"
            );
        }
    }
}
