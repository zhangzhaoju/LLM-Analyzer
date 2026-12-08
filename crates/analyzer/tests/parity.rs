//! GenZ parity 基准测试。
//!
//! fixtures 由 `tools/gen_parity.py` 调用真实 GenZ
//! (https://github.com/astra-sim/GenZ-LLM-Analyzer,现已更名 ECHELON,API 兼容)生成:
//!   - `fixtures/parity.json`  人读/审计用
//!   - `fixtures/parity_data.rs` 本测试 `include!` 的零依赖数据(crate 不能引 serde_json)
//!
//! 口径换算(重要,先手动对齐过单组再批量):
//!   - GenZ `prefill_modeling(system_eff=1)["Latency"]` = TTFT(ms)
//!   - GenZ `decode_modeling(Bb=1, system_eff=1)["Latency"]` = TPOT(ms)
//!     (Bb 是 beam 参数,GenZ 默认 4,必须显式置 1 才是我们的口径)
//!   - GenZ summary_table 的 "Total Weights (MB)" / "KV Cache (MB)" 是
//!     2^20 字节的 MiB,且是 **TP 分片后每卡** 的需求(GenZ 内存检查即按此
//!     与单卡容量比较);Rust `Report::weight_bytes` / `kv_bytes` 同为每卡口径,
//!     故 `rust_bytes == genz_mb * 2^20`。
//!   - KV 窗口 = input + output token(两侧一致,已用 8B/H100/2048+256 验证 288 MiB)。
//!   - fixture 覆盖矩阵的全部五档:bf16 / fp8 / int8 / int4 / fp32(共 28 组,含 sub-byte
//!     的 int4 行)。fp4 / int2 不在矩阵里,它们的内存口径只有 Rust 侧的单测;
//!     另有一条专门的 int4 用例按完整精度钉住真实 GenZ 输出
//!     (`analyze.rs::int4_matches_live_genz_output`)。

#![cfg(test)]

mod fixtures {
    include!("fixtures/parity_data.rs");
}

use analyzer::model::models;
use analyzer::npu::systems;
use analyzer::{analyze, Analysis, Bits};
use fixtures::CASES;

const TOL: f64 = 0.01; // ±1%

fn bits_from_str(s: &str) -> Bits {
    match s {
        "bf16" => Bits::Bf16,
        "fp8" => Bits::Fp8,
        "fp32" => Bits::Fp32,
        "int8" => Bits::Int8,
        "int4" => Bits::Int4,
        "fp4" => Bits::Fp4,
        "int2" => Bits::Int2,
        _ => panic!("未知 bits: {s}"),
    }
}

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b
}

/// cases 为空(降级路径:网络不通,fixtures 未生成)时跳过而非失败。
/// CASES 由生成器产出恒非空,此分支仅为降级保护。
#[test]
#[allow(clippy::const_is_empty)]
fn genz_parity() {
    if CASES.is_empty() {
        eprintln!("parity fixtures 未生成(cases 为空),运行 tools/gen_parity.py 生成");
        return;
    }
    let mut max_ttft = 0.0f64;
    let mut max_tpot = 0.0f64;
    let mut max_w = 0.0f64;
    let mut max_kv = 0.0f64;
    let mib = 1024.0 * 1024.0;
    for c in CASES {
        let model = models::get(c.model).unwrap_or_else(|| panic!("模型不存在: {}", c.model));
        let system = systems::get(c.system).unwrap_or_else(|| panic!("系统不存在: {}", c.system));
        let a = Analysis {
            batch_size: c.batch,
            input_tokens: c.input,
            output_tokens: c.output,
            tp: c.tp,
            bits: bits_from_str(c.bits),
        };
        let r = analyze(model, &system, &a).expect("analyze 失败");

        let e_ttft = rel_err(r.ttft_ms, c.ttft_ms);
        let e_tpot = rel_err(r.tpot_ms, c.tpot_ms);
        // GenZ 的 MB 是 2^20;且 GenZ 的 Total Weights 按 tied-embedding 口径
        // **不含 lm_head/classifier**,而 Rust 的 Head GEMM 计入未 tie 的
        // V×D 权重(TP 下按 vocab 分片)。换算:
        //   rust_weight_bytes == genz_mb * 2^20 + ceil(V/tp)*D*bytes_per_elem
        let lm_head = (model.vocab_size.div_ceil(c.tp as u64) as f64)
            * model.hidden_size as f64
            * analyzer::units::mem_multiplier(bits_from_str(c.bits));
        let e_w = rel_err(r.weight_bytes as f64, c.weights_mb * mib + lm_head);
        let e_kv = rel_err(r.kv_bytes as f64, c.kv_mb * mib);
        max_ttft = max_ttft.max(e_ttft);
        max_tpot = max_tpot.max(e_tpot);
        max_w = max_w.max(e_w);
        max_kv = max_kv.max(e_kv);

        let label = format!("{}/{}/tp{}", c.model, c.system, c.tp);
        assert!(
            e_ttft < TOL,
            "{label}: ttft rust={} genz={} rel_err={e_ttft:.4}",
            r.ttft_ms,
            c.ttft_ms
        );
        assert!(
            e_tpot < TOL,
            "{label}: tpot rust={} genz={} rel_err={e_tpot:.4}",
            r.tpot_ms,
            c.tpot_ms
        );
        assert!(
            e_w < TOL,
            "{label}: weights rust={} genz={}MiB rel_err={e_w:.4}",
            r.weight_bytes,
            c.weights_mb
        );
        assert!(
            e_kv < TOL,
            "{label}: kv rust={} genz={}MiB rel_err={e_kv:.4}",
            r.kv_bytes,
            c.kv_mb
        );
    }
    eprintln!(
        "parity: {} cases, max rel err ttft={max_ttft:.4} tpot={max_tpot:.4} \
         weights={max_w:.4} kv={max_kv:.4}",
        CASES.len()
    );
}
