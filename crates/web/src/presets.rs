//! 一键预设场景:把「模型 + 芯片 + 规模 + 精度 + TP」整套配置一次套用。
//!
//! 每个预设都对应一次真实部署里常见的组合,便于快速看到典型量级,
//! 也省去手动翻长下拉框的功夫。

use analyzer::Bits;
use leptos::prelude::*;

use crate::state::AppCtx;

/// 预设场景(全部指向内置表,不产生自定义模型/系统)
pub struct Preset {
    /// 按钮上的短标签
    pub label: &'static str,
    /// 悬停提示(完整说明)
    pub hint: &'static str,
    pub model: &'static str,
    pub system: &'static str,
    pub batch: u64,
    pub in_len: u64,
    pub out_len: u64,
    pub tp: u32,
    pub bits: Bits,
}

/// 预设清单。顺序即按钮顺序:从「单卡基线」到「多卡 / 混合注意力 / MoE / MLA / 量化 / 长上下文 / 高并发」;
/// 相邻两个一行,新增预设成对加以保持网格整齐。
pub const PRESETS: &[Preset] = &[
    Preset {
        label: "8B 单卡",
        hint: "Llama-3.1-8B · 单卡 H100 · bf16 · 2K 上下文",
        model: "meta-llama/Llama-3.1-8B",
        system: "H100_GPU",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 1,
        bits: Bits::Bf16,
    },
    Preset {
        label: "70B 8卡",
        hint: "Llama-3.1-70B · 8×H100 张量并行 · bf16 · 2K 上下文",
        model: "meta-llama/Llama-3.1-70B",
        system: "H100_GPU",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 8,
        bits: Bits::Bf16,
    },
    Preset {
        label: "70B 昇腾",
        hint: "Llama-3.1-70B · 8×Ascend 910C · bf16 · 2K 上下文",
        model: "meta-llama/Llama-3.1-70B",
        system: "Ascend910C",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 8,
        bits: Bits::Bf16,
    },
    Preset {
        label: "Qwen 32B",
        hint: "Qwen2.5-32B · 4×H100 · bf16 · 2K 上下文",
        model: "Qwen/Qwen2.5-32B",
        system: "H100_GPU",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 4,
        bits: Bits::Bf16,
    },
    Preset {
        label: "Qwen3.8 27B",
        hint: "Qwen3.8-27B(混合注意力 48 GDN + 16 全注意力)· 单卡 H100 · bf16 · 2K 上下文",
        model: "Qwen/Qwen3.8-27B",
        system: "H100_GPU",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 1,
        bits: Bits::Bf16,
    },
    Preset {
        label: "Qwen3.8 32K",
        hint: "Qwen3.8-27B · 单卡 H100 · bf16 · 32K 输入 + 1K 输出(KV 只算 16 层,长上下文显存几乎不涨)",
        model: "Qwen/Qwen3.8-27B",
        system: "H100_GPU",
        batch: 1,
        in_len: 32768,
        out_len: 1024,
        tp: 1,
        bits: Bits::Bf16,
    },
    Preset {
        label: "Qwen4 35B",
        hint: "Qwen4-35B-A3B(MoE 256×8 + 1 共享 · 稀疏注意力 · GDN)· 单卡 H100 · bf16 · 2K 上下文",
        model: "Qwen/Qwen4-35B-A3B",
        system: "H100_GPU",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 1,
        bits: Bits::Bf16,
    },
    Preset {
        label: "Qwen4 35B 32K",
        hint: "Qwen4-35B-A3B · 单卡 H100 · bf16 · 32K 输入 + 1K 输出(稀疏注意力只读预算内 2048 token)",
        model: "Qwen/Qwen4-35B-A3B",
        system: "H100_GPU",
        batch: 1,
        in_len: 32768,
        out_len: 1024,
        tp: 1,
        bits: Bits::Bf16,
    },
    Preset {
        label: "GLM-5.3 8卡",
        hint: "GLM-5.3(MLA + DSA 稀疏注意力 · MoE 256×8 + 1 共享)· 8×GH200(H200 级)· fp8 · 8K 输入 + 1K 输出",
        model: "zai-org/GLM-5.3",
        system: "GH200_GPU",
        batch: 1,
        in_len: 8192,
        out_len: 1024,
        tp: 8,
        bits: Bits::Fp8,
    },
    Preset {
        label: "GLM-5.3 32K",
        hint: "GLM-5.3 · 8×GH200 · fp8 · 32K 输入 + 1K 输出(DSA 只读预算内 2048 token,KV 每 token 仅 93 KiB)",
        model: "zai-org/GLM-5.3",
        system: "GH200_GPU",
        batch: 1,
        in_len: 32768,
        out_len: 1024,
        tp: 8,
        bits: Bits::Fp8,
    },
    Preset {
        label: "GLM-Flash 8卡",
        hint: "GLM-5.3-Flash(KDA + MLA/DSA 混合注意力 · MoE 288×8 + 1 共享)· 8×H100(TP 8)· fp8 · 8K 输入 + 1K 输出",
        model: "zai-org/GLM-5.3-Flash",
        system: "H100_GPU",
        batch: 1,
        in_len: 8192,
        out_len: 1024,
        tp: 8,
        bits: Bits::Fp8,
    },
    Preset {
        label: "GLM-Flash 32K",
        hint: "GLM-5.3-Flash · 8×H100(TP 8)· fp8 · 32K 输入 + 1K 输出(稀疏注意力只读预算内 2048 token,KV 每 token 仅 16.5 KiB)",
        model: "zai-org/GLM-5.3-Flash",
        system: "H100_GPU",
        batch: 1,
        in_len: 32768,
        out_len: 1024,
        tp: 8,
        bits: Bits::Fp8,
    },
    Preset {
        label: "DS-V4.1 8卡",
        hint: "DeepSeek-V4.1-Flash(CED 编码器-解码器 · CSA2 压缩稀疏注意力 + 滑动窗口 · Engram · MoE 384×6 + 1 共享)· 8×H100(TP 8)· fp8 · 8K 输入 + 1K 输出",
        model: "deepseek-ai/DeepSeek-V4.1-Flash",
        system: "H100_GPU",
        batch: 1,
        in_len: 8192,
        out_len: 1024,
        tp: 8,
        bits: Bits::Fp8,
    },
    Preset {
        label: "DS-V4.1 32K",
        hint: "DeepSeek-V4.1-Flash · 8×H100(TP 8)· fp8 · 32K 输入 + 1K 输出(CED:prefill 只跑编码器;CSA2:KV 每 token 仅 890 B)",
        model: "deepseek-ai/DeepSeek-V4.1-Flash",
        system: "H100_GPU",
        batch: 1,
        in_len: 32768,
        out_len: 1024,
        tp: 8,
        bits: Bits::Fp8,
    },
    Preset {
        label: "405B 8卡",
        hint: "Llama-3.1-405B · 8×B100 · bf16 · 2K 上下文",
        model: "meta-llama/Llama-3.1-405B",
        system: "B100",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 8,
        bits: Bits::Bf16,
    },
    Preset {
        label: "int4 量化",
        hint: "Llama-3.1-8B · 8×H100 · int4 量化 · 2K 上下文",
        model: "meta-llama/Llama-3.1-8B",
        system: "H100_GPU",
        batch: 1,
        in_len: 2048,
        out_len: 256,
        tp: 8,
        bits: Bits::Int4,
    },
    Preset {
        label: "长上下文 32K",
        hint: "Llama-3.1-8B · 单卡 H100 · bf16 · 32K 输入 + 1K 输出",
        model: "meta-llama/Llama-3.1-8B",
        system: "H100_GPU",
        batch: 1,
        in_len: 32768,
        out_len: 1024,
        tp: 1,
        bits: Bits::Bf16,
    },
    Preset {
        label: "高并发 b=64",
        hint: "Llama-3.1-8B · 单卡 H100 · bf16 · batch 64 · 2K 上下文",
        model: "meta-llama/Llama-3.1-8B",
        system: "H100_GPU",
        batch: 64,
        in_len: 2048,
        out_len: 256,
        tp: 1,
        bits: Bits::Bf16,
    },
];

/// 套用预设:回到内置表(清掉自定义模型/系统),并写入规模、并行度与精度。
pub fn apply(ctx: &AppCtx, p: &Preset) {
    ctx.custom_model.set(None);
    ctx.custom_system.set(None);
    ctx.model_key.set(p.model);
    ctx.system_key.set(p.system);
    ctx.batch.set(p.batch);
    ctx.in_len.set(p.in_len);
    ctx.out_len.set(p.out_len);
    ctx.tp.set(p.tp);
    ctx.bits.set(p.bits);
}

/// 当前配置是否与预设逐项相同(预设按钮的选中态)。
/// 自定义模型/系统生效时一律不算 —— 预设都指向内置表。
pub fn is_active(ctx: &AppCtx, p: &Preset) -> bool {
    ctx.custom_model.get().is_none()
        && ctx.custom_system.get().is_none()
        && ctx.model_key.get() == p.model
        && ctx.system_key.get() == p.system
        && ctx.batch.get() == p.batch
        && ctx.in_len.get() == p.in_len
        && ctx.out_len.get() == p.out_len
        && ctx.tp.get() == p.tp
        && ctx.bits.get() == p.bits
}

/// 预设按钮条(侧栏顶部):一键切换整套场景。
#[component]
pub fn PresetBar() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    view! {
        <section class="panel panel--side presets">
            <h2 class="sidebar-title">"预设场景"</h2>
            <div class="preset-list">
                {PRESETS.iter().map(|p| {
                    let ctx = ctx.clone();
                    let ctx_a = ctx.clone();
                    view! {
                        <button
                            type="button"
                            class="preset-chip"
                            class:active=move || is_active(&ctx_a, p)
                            title=p.hint
                            on:click=move |_| apply(&ctx, p)
                        >
                            {p.label}
                        </button>
                    }
                }).collect_view()}
            </div>
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use analyzer::model::models;
    use analyzer::npu::systems;

    #[test]
    fn every_preset_points_at_builtin_entries() {
        for p in PRESETS {
            assert!(
                models::get(p.model).is_some(),
                "预设 {} 的模型不存在: {}",
                p.label,
                p.model
            );
            assert!(
                systems::get(p.system).is_some(),
                "预设 {} 的系统不存在: {}",
                p.label,
                p.system
            );
            assert!(p.batch >= 1 && p.in_len >= 1 && p.out_len >= 1 && p.tp >= 1);
        }
    }

    #[test]
    fn labels_are_unique() {
        let mut labels: Vec<&str> = PRESETS.iter().map(|p| p.label).collect();
        labels.sort_unstable();
        let before = labels.len();
        labels.dedup();
        assert_eq!(before, labels.len(), "预设标签必须唯一");
    }

    #[test]
    fn apply_switches_whole_config() {
        let ctx = AppCtx::new();
        let p = PRESETS.iter().find(|p| p.label == "int4 量化").unwrap();
        apply(&ctx, p);
        assert_eq!(ctx.model_key.get(), p.model);
        assert_eq!(ctx.system_key.get(), p.system);
        assert_eq!(ctx.batch.get(), p.batch);
        assert_eq!(ctx.in_len.get(), p.in_len);
        assert_eq!(ctx.out_len.get(), p.out_len);
        assert_eq!(ctx.tp.get(), p.tp);
        assert_eq!(ctx.bits.get(), p.bits);
        assert!(ctx.custom_model.get().is_none());
        assert!(ctx.custom_system.get().is_none());
    }

    /// 选中态:套用某预设后恰好它为 active;改任一参数或进入自定义后不再 active。
    #[test]
    fn active_preset_tracks_config() {
        let ctx = AppCtx::new();
        assert!(
            PRESETS.iter().all(|p| !is_active(&ctx, p)),
            "默认配置不对应任何预设"
        );
        for p in PRESETS {
            apply(&ctx, p);
            let active: Vec<&str> = PRESETS
                .iter()
                .filter(|q| is_active(&ctx, q))
                .map(|q| q.label)
                .collect();
            assert_eq!(active, vec![p.label], "套用 {} 后只有它处于选中态", p.label);
        }
        apply(&ctx, &PRESETS[0]);
        ctx.batch.set(ctx.batch.get() + 1);
        assert!(
            PRESETS.iter().all(|p| !is_active(&ctx, p)),
            "改了 batch 后不应再有选中态"
        );
        apply(&ctx, &PRESETS[0]);
        ctx.custom_model.set(Some(ctx.model()));
        assert!(
            PRESETS.iter().all(|p| !is_active(&ctx, p)),
            "自定义模型生效时不算选中(预设都指向内置表)"
        );
    }
}
