//! README「内置目录」表与代码的一致性守卫。
//!
//! 这两张表是手写维护的,历史上出现过**系统性**错误:每个模型的 KV/token 都少写
//! 了一半(8B 写成 64 KiB,实际是 128 KiB),而且没有任何测试能发现 —— 文档里的
//! 数字不会自己举手。
//!
//! 这个测试把表格钉在代码上:
//! - 模型表:参数量与 KV/token 必须与 `models::MODELS` 逐值一致(KV 钉在 checkpoint 格式上的模型
//!   按那个格式算,不按 bf16:DeepSeek-V4.1-Flash 是 890 B)
//! - 系统表:峰值算力 / 显存 / 带宽 / 互联 / 链路延迟脚注必须与 `systems::SYSTEMS` 逐值一致
//!
//! 中英两份 README 都要过。

use analyzer::model::models;
use analyzer::npu::systems;
use analyzer::units::Bits;

/// (README 里的显示名, `models::MODELS` 里的 name)
const DISPLAY: &[(&str, &str)] = &[
    ("Llama 3.1 8B", "meta-llama/Llama-3.1-8B"),
    ("Llama 3.1 70B", "meta-llama/Llama-3.1-70B"),
    ("Llama 3.1 405B", "meta-llama/Llama-3.1-405B"),
    ("Llama 3.2 1B", "meta-llama/Llama-3.2-1B"),
    ("Llama 3.2 3B", "meta-llama/Llama-3.2-3B"),
    ("Llama 2 7B", "meta-llama/Llama-2-7B"),
    ("Mistral 7B", "mistralai/Mistral-7B"),
    ("Qwen 2.5 7B", "Qwen/Qwen2.5-7B"),
    ("Qwen 2.5 14B", "Qwen/Qwen2.5-14B"),
    ("Qwen 2.5 32B", "Qwen/Qwen2.5-32B"),
    ("Qwen 3.8 27B", "Qwen/Qwen3.8-27B"),
    ("Qwen 4 35B-A3B", "Qwen/Qwen4-35B-A3B"),
    ("GLM-5.3", "zai-org/GLM-5.3"),
    ("GLM-5.3-Flash", "zai-org/GLM-5.3-Flash"),
    ("DeepSeek-V4.1-Flash", "deepseek-ai/DeepSeek-V4.1-Flash"),
];

const READMES: &[&str] = &["README.md", "README.zh-CN.md"];

fn readme_text(name: &str) -> String {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::fs::read_to_string(root.join(name)).unwrap_or_else(|e| panic!("读不到 {name}: {e}"))
}

#[test]
fn readme_model_table_matches_code() {
    for readme in READMES.iter().copied() {
        let text = readme_text(readme);
        for (display, name) in DISPLAY.iter().copied() {
            let m = models::get(name).unwrap_or_else(|| panic!("内置表里没有 {name}"));
            let params_b = m.total_params() as f64 / 1e9;
            let kv_kib = m.kv_bytes_per_token(Bits::Bf16) / 1024.0;

            let row = text
                .lines()
                .find(|l| l.starts_with(&format!("| {display}")))
                .unwrap_or_else(|| panic!("{readme}: 找不到「{display}」那一行"));

            // 按单元格精确比较:子串匹配下 "18.0 B".contains("8.0 B") 也为真
            let cells: Vec<&str> = row.split('|').map(str::trim).collect();
            let has = |want: String| cells.iter().any(|c| *c == want);
            // KV/token 不足 1 KiB 的模型(DeepSeek-V4.1-Flash:890 B)在 README 里写字节;
            // 恰有半 KiB 的(GLM-5.3-Flash:16.5)写一位小数,其余写整数
            let kv_text = if kv_kib < 1.0 {
                format!("{:.0} B", m.kv_bytes_per_token(Bits::Bf16))
            } else if kv_kib.fract() == 0.0 {
                format!("{kv_kib:.0} KiB")
            } else {
                format!("{kv_kib:.1} KiB")
            };
            let (want_params, want_kv) = (format!("{params_b:.1} B"), kv_text);
            assert!(
                has(want_params.clone()),
                "{readme}「{display}」:应有单元格恰为「{want_params}」,实际行 = {row}"
            );
            assert!(
                has(want_kv.clone()),
                "{readme}「{display}」:应有单元格恰为「{want_kv}」,实际行 = {row}"
            );
        }
    }
}

/// DISPLAY 必须覆盖内置表里的每一个模型 —— 加了模型却忘了写 README 行要能被发现。
#[test]
fn display_map_covers_every_builtin_model() {
    for m in models::all() {
        assert!(
            DISPLAY.iter().any(|(_, name)| *name == m.name),
            "内置模型 {} 没有在 readme_catalog::DISPLAY 里登记 —— README 的目录表会漏掉它",
            m.name
        );
    }
    assert_eq!(DISPLAY.len(), models::all().count(), "DISPLAY 里有多余条目");
}

/// 系统表在 README 里的行首显示名(英文版写法;中文版把 "Ascend " 换成「昇腾 」,其余相同)。
/// (README 行首显示名, `systems::SYSTEMS` 里的 name)
const SYSTEM_DISPLAY: &[(&str, &str)] = &[
    ("A100 40GB", "A100_40GB_GPU"),
    ("A100 80GB", "A100_80GB_GPU"),
    ("H100", "H100_GPU"),
    ("GH200", "GH200_GPU"),
    ("B100", "B100"),
    ("GB200", "GB200"),
    ("MI300X", "MI300X"),
    ("MI325X", "MI325X"),
    ("TPUv4", "TPUv4"),
    ("TPUv5e", "TPUv5e"),
    ("TPUv5p", "TPUv5p"),
    ("TPUv6", "TPUv6"),
    ("Gaudi 3", "Gaudi3"),
    ("Ascend 910B", "Ascend910B"),
    ("Ascend 910C", "Ascend910C"),
    ("Ascend 950PR", "Ascend950PR"),
    ("Ascend 950DT", "Ascend950DT"),
];

/// 峰值算力的 README 写法:≥1000 TF 用 PF(2 位小数、去掉尾零),否则 TF(整数)。
///
/// 用整数运算做四舍五入:1835 TF = 1.835 PF,按十进制应进位成 1.84(README 的写法);
/// 走 f64 的 `{:.2}` 会因二进制表示误差得到 1.83,把正确的文档误报成漂移。
fn peak_text(tflops: f64) -> String {
    let tf = tflops as u64;
    assert_eq!(tflops, tf as f64, "内置表的峰值算力应为整 TF:{tflops}");
    if tf >= 1000 {
        let hundredths = (tf + 5) / 10; // 四舍五入到 0.01 PF
        let pf = format!("{}.{:02}", hundredths / 100, hundredths % 100);
        format!("{} PF", pf.trim_end_matches('0').trim_end_matches('.'))
    } else {
        format!("{tf} TF")
    }
}

/// 系统表逐值核对:芯片加了、规格改了,README 两份都得跟上。
#[test]
fn readme_system_table_matches_code() {
    for readme in READMES.iter().copied() {
        let text = readme_text(readme);
        let zh = readme.contains("zh-CN");
        for (display, name) in SYSTEM_DISPLAY.iter().copied() {
            let shown = if zh {
                display.replacen("Ascend ", "昇腾 ", 1)
            } else {
                display.to_string()
            };
            let s = systems::get(name).unwrap_or_else(|| panic!("内置表里没有 {name}"));
            let row = text
                .lines()
                .find(|l| l.starts_with(&format!("| {shown} |")))
                .unwrap_or_else(|| panic!("{readme}: 找不到「{shown}」那一行"));

            // 按单元格比较,允许前后缀(「128 GiB · HiBL」「HCCS 392 GiB/s」「900 GiB/s³」),
            // 但前缀 / 后缀必须以非字母数字字符与规格隔开。不用子串匹配:
            // 那会把 "1600 GiB/s" 当成含 "600 GiB/s"(Ascend 910B 那一行写错也测不出)。
            let cells: Vec<&str> = row.split('|').map(str::trim).collect();
            let has = |want: &str| {
                cells.iter().any(|c| {
                    *c == want
                        || c.strip_prefix(want).is_some_and(|rest| {
                            rest.starts_with(|ch: char| !ch.is_ascii_alphanumeric())
                        })
                        || c.strip_suffix(want).is_some_and(|rest| {
                            rest.ends_with(|ch: char| !ch.is_ascii_alphanumeric())
                        })
                })
            };
            for (what, expect) in [
                ("峰值算力", peak_text(s.flops_tflops)),
                ("显存", format!("{} GiB", s.mem_size_gb)),
                ("HBM 带宽", format!("{} GiB/s", s.mem_bw_gib)),
                ("片间互联", format!("{} GiB/s", s.icn_bw_gib)),
            ] {
                assert!(
                    has(&expect),
                    "{readme}「{shown}」:{what} 应有单元格为「{expect}」,实际行 = {row}"
                );
            }
            // 链路延迟不是 1 µs 的芯片,行尾用脚注 ³ 标注
            assert_eq!(
                row.contains('³'),
                s.icn_latency_us != 1.0,
                "{readme}「{shown}」:链路延迟 {} µs 与脚注 ³ 的标注不一致,实际行 = {row}",
                s.icn_latency_us
            );
        }
    }
}

/// SYSTEM_DISPLAY 必须覆盖内置表里的每一款芯片 —— 加了芯片却忘了写 README 行要能被发现。
#[test]
fn system_display_map_covers_every_builtin_system() {
    for s in systems::all() {
        assert!(
            SYSTEM_DISPLAY.iter().any(|(_, name)| *name == s.name),
            "内置芯片 {} 没有在 readme_catalog::SYSTEM_DISPLAY 里登记 —— README 的系统表会漏掉它",
            s.name
        );
    }
    assert_eq!(
        SYSTEM_DISPLAY.len(),
        systems::all().count(),
        "SYSTEM_DISPLAY 里有多余条目"
    );
}
