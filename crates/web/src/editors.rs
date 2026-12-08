//! 自定义模型 / 系统编辑器(Task 14)。
//! 顶栏选中「自定义…」后,左栏下方展开对应表单;
//! 数字输入 blur(change)提交,非法值红框不写入,语义错误就地红字。

use analyzer::{Bits, ModelConfig, NpuSpec};
use leptos::prelude::*;

use crate::fmt;
use crate::state::AppCtx;

/// 下拉自定义项的哨兵 value(panels.rs SelectSignal 使用)。
pub const CUSTOM_SENTINEL: &str = "__custom__";
/// 自定义项显示文案。
pub const CUSTOM_LABEL: &str = "自定义…";

/// 选中「自定义…」时以当前生效模型为模板拷贝;切回内置置 None。
pub fn enter_custom_model(ctx: &AppCtx) {
    if ctx.custom_model.get_untracked().is_none() {
        let mut m = ctx.model();
        m.name = "自定义模型";
        ctx.custom_model.set(Some(m));
    }
    ctx.model_key.set(CUSTOM_SENTINEL);
}

/// 选中「自定义…」时以当前生效系统为模板拷贝;切回内置置 None。
pub fn enter_custom_system(ctx: &AppCtx) {
    if ctx.custom_system.get_untracked().is_none() {
        let mut s = ctx.system();
        s.name = "自定义系统";
        ctx.custom_system.set(Some(s));
    }
    ctx.system_key.set(CUSTOM_SENTINEL);
}

/// 下拉变更分发:v 为哨兵 → 进入自定义;否则回到内置。
///
/// 回到内置时**先设 key 再清 custom**:反过来会有「custom 已是 None、key 仍是哨兵」的
/// 中间态,那一拍里 `AppCtx::model()` 会去静态表查哨兵而 panic。现在没触发只是因为
/// Effect 走微任务、两次写入都完成后才重算;这个顺序下两种中间态都合法(自定义优先)。
pub fn on_model_change(ctx: &AppCtx, v: &'static str) {
    if v == CUSTOM_SENTINEL {
        enter_custom_model(ctx);
    } else {
        ctx.model_key.set(v);
        ctx.custom_model.set(None);
    }
}

pub fn on_system_change(ctx: &AppCtx, v: &'static str) {
    if v == CUSTOM_SENTINEL {
        enter_custom_system(ctx);
    } else {
        ctx.system_key.set(v);
        ctx.custom_system.set(None);
    }
}

// ---------- host 可测的校验 ----------

/// KV 头数不得超过注意力头数(相等允许)。
pub fn kv_heads_invalid(num_kv_heads: u64, num_heads: u64) -> bool {
    num_kv_heads > num_heads
}

/// 浮点范围校验(含端点;NaN 一律不合法)。
pub fn f64_in_range(v: f64, min: f64, max: f64) -> bool {
    v.is_finite() && v >= min && v <= max
}

// ---------- 组件 ----------

/// 左栏下方的编辑器容器:custom_* 为 Some 时展开对应表单。
#[component]
pub fn CustomEditors() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");
    // 「是否自定义」收进 Memo:值不变就不通知下游。若在闭包里直接读 custom_model,
    // 每次提交字段(patch → set)都会重跑闭包、整块重建表单 —— 键盘焦点掉回 body,
    // 各字段的本地态(红框/红字)也被重置。
    let ctx_m = ctx.clone();
    let ctx_s = ctx.clone();
    let model_open: Memo<bool> = Memo::new(move |_| ctx_m.custom_model.with(|c| c.is_some()));
    let system_open: Memo<bool> = Memo::new(move |_| ctx_s.custom_system.with(|c| c.is_some()));
    view! {
        {move || model_open.get().then(|| view! { <ModelEditor/> }.into_any())}
        {move || system_open.get().then(|| view! { <SystemEditor/> }.into_any())}
    }
}

/// 修改 custom_model 的一个字段。
fn patch_model(ctx: &AppCtx, f: impl FnOnce(&mut ModelConfig)) {
    if let Some(mut m) = ctx.custom_model.get_untracked() {
        f(&mut m);
        ctx.custom_model.set(Some(m));
    }
}

/// 修改 custom_system 的一个字段。
fn patch_system(ctx: &AppCtx, f: impl FnOnce(&mut NpuSpec)) {
    if let Some(mut s) = ctx.custom_system.get_untracked() {
        f(&mut s);
        ctx.custom_system.set(Some(s));
    }
}

/// 数字输入行(blur 提交):空/越界 → 红框不写入;
/// integer=true 时非整数也判为非法(模型的维度字段必须为整数 ——
/// 之前 `v as u64` 会把 100.9 静默截成 100,用户看不出发生了什么);
/// error 闭包提供就地红字(语义校验,如 KV 头数)。
#[allow(clippy::too_many_arguments)]
fn num_field_view(
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    integer: bool,
    get: impl Fn() -> String + Clone + Send + Sync + 'static,
    set: impl Fn(f64) + Clone + Send + Sync + 'static,
    error: impl Fn() -> Option<&'static str> + Clone + Send + Sync + 'static,
) -> impl IntoView {
    let invalid: RwSignal<bool> = RwSignal::new(false);
    view! {
        <div class="numfield editor-field">
            <label>
                <span class="numlabel">{label}</span>
                <input type="number"
                    class=move || if invalid.get() { "invalid" } else { "" }
                    min=min.to_string() max=max.to_string() step=step.to_string()
                    prop:value=get.clone()
                    on:change=move |ev| {
                        let txt = event_target_value(&ev).trim().to_string();
                        // 解析一次:非法(含小数)→ 红框不写入
                        let parsed = txt.parse::<f64>().ok().filter(|v| {
                            f64_in_range(*v, min, max) && (!integer || v.fract() == 0.0)
                        });
                        match parsed {
                            Some(v) => {
                                invalid.set(false);
                                set(v);
                            }
                            None => invalid.set(true),
                        }
                    }
                />
            </label>
            {move || error().map(|msg| view! { <span class="field-error">{msg}</span> })}
        </div>
    }
}

/// 模型表单单个字段(返回 AnyView 以便普通函数复用)。
#[allow(clippy::too_many_arguments)]
fn model_field(
    ctx: &AppCtx,
    kv_bad: RwSignal<bool>,
    label: &'static str,
    min: u64,
    max: u64,
    is_kv: bool,
    get: fn(&ModelConfig) -> u64,
    setf: fn(&mut ModelConfig, u64),
) -> AnyView {
    let ctx_g = ctx.clone();
    let ctx_s = ctx.clone();
    num_field_view(
        label,
        min as f64,
        max as f64,
        1.0,
        true,
        move || {
            ctx_g
                .custom_model
                .get()
                .map(|m| get(&m).to_string())
                .unwrap_or_default()
        },
        move |v| {
            let v = v as u64;
            // KV 头数字段:超过注意力头数时不写入、红字提示(判定复用纯函数谓词,便于单测)
            if is_kv {
                let attn = ctx_s
                    .custom_model
                    .get_untracked()
                    .map(|m| m.num_attention_heads)
                    .unwrap_or(u64::MAX);
                if kv_heads_invalid(v, attn) {
                    kv_bad.set(true);
                    return;
                }
                kv_bad.set(false);
            }
            patch_model(&ctx_s, move |m| setf(m, v));
        },
        move || {
            // 红字只出现在 KV 头数字段自己下面(其余字段与这条校验无关)
            if is_kv && kv_bad.get() {
                Some("KV 头数不能超过注意力头数")
            } else {
                None
            }
        },
    )
    .into_any()
}

/// 模型编辑表单 + 派生信息(参数量 / KV 每 token)。
#[component]
pub fn ModelEditor() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");

    // KV 头数语义错误:本地态,输入合法但不写入时红字提示
    let kv_bad: RwSignal<bool> = RwSignal::new(false);

    // 派生信息:随表单与精度实时更新
    let ctx_i = ctx.clone();
    let derived: Memo<(u64, f64)> = Memo::new(move |_| {
        ctx_i
            .custom_model
            .get()
            .map(|m| (m.total_params(), m.kv_bytes_per_token(ctx_i.bits.get())))
            .unwrap_or((0, 0.0))
    });
    // MLA / 混合注意力 / MoE / 稀疏注意力 / CSA2 / CED / Engram / 门控残差 / mHC / PLE 这些参数没有表单字段,沿用进入
    // 自定义时的起点模型(内置表里只有 Qwen3.8-27B、Qwen4-35B-A3B、GLM-5.3、GLM-5.3-Flash 与 DeepSeek-V4.1-Flash 带这些
    // 结构);这里把「继承了什么」写出来,免得用户以为层数一改 KV 就该按全部层算、或者 FFN 该按 intermediate_size 算。
    let ctx_h = ctx.clone();
    let inherited_note: Memo<Option<String>> =
        Memo::new(move |_| inherited_features(&ctx_h.custom_model.get()?, ctx_h.bits.get()));

    view! {
        <section class="panel panel--side editor">
            <h2 class="sidebar-title">"自定义模型"</h2>
            {model_field(&ctx, kv_bad, "vocab_size", 1, 1_000_000, false, |m| m.vocab_size, |m, v| m.vocab_size = v)}
            {model_field(&ctx, kv_bad, "hidden_size", 64, 131_072, false, |m| m.hidden_size, |m, v| m.hidden_size = v)}
            {model_field(&ctx, kv_bad, "intermediate_size", 1, 1_000_000, false, |m| m.intermediate_size, |m, v| m.intermediate_size = v)}
            {model_field(&ctx, kv_bad, "num_ffi", 1, 8, false, |m| m.num_ffi, |m, v| m.num_ffi = v)}
            {model_field(&ctx, kv_bad, "num_decoder_layers", 1, analyzer::MAX_DECODER_LAYERS, false, |m| m.num_decoder_layers, |m, v| m.num_decoder_layers = v)}
            {model_field(&ctx, kv_bad, "num_attention_heads", 1, 1024, false, |m| m.num_attention_heads, |m, v| m.num_attention_heads = v)}
            {model_field(&ctx, kv_bad, "num_key_value_heads", 1, 1024, true, |m| m.num_key_value_heads, |m, v| m.num_key_value_heads = v)}
            {model_field(&ctx, kv_bad, "head_dim", 1, 512, false, |m| m.head_dim, |m, v| m.head_dim = v)}
            <div class="editor-derived">
                {move || format!("参数量: {}", fmt::count(derived.get().0 as f64))}
                <br/>
                {move || format!("KV / token: {}", fmt::bytes(derived.get().1))}
                {move || {
                    inherited_note
                        .get()
                        .map(|n| view! { <br/> <span class="editor-note">{n}</span> })
                }}
            </div>
        </section>
    }
}

/// 自定义模型从起点模型继承、但没有表单字段的结构:拼成一句提示(没有则 None)。
pub fn inherited_features(m: &ModelConfig, bits: Bits) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(h) = &m.hybrid {
        let l = &h.linear;
        // KDA 的门控走低秩投影(rank r);GDN 是每头标量门 + 整份输出门,不用另说
        let linear_kind = if l.gate_rank > 0 {
            format!("(KDA,门控低秩秩 {})", l.gate_rank)
        } else {
            String::new()
        };
        parts.push(format!(
            "混合注意力:每 {} 层 1 个全注意力层 → {} 全 / {} 线性,线性层 {} 键头 × {} / {} 值头 × {}{linear_kind},状态 {} / 序列",
            h.full_attention_interval,
            m.full_attention_layers(),
            m.linear_attention_layers(),
            l.key_heads,
            l.key_dim,
            l.value_heads,
            l.value_dim,
            fmt::bytes(m.state_bytes_per_seq(bits) as f64)
        ));
    }
    if let Some(ma) = &m.mla {
        let out = if ma.out_rank > 0 {
            format!(
                ";输出投影 {} 组 × {} 的分组低秩",
                ma.out_groups, ma.out_rank
            )
        } else {
            String::new()
        };
        parts.push(if !ma.kv_up {
            format!(
                "MLA:{} 头,Q 秩 {} / KV 秩 {},键与值都是潜向量、没有 KV 升维{out}(head_dim 与 num_key_value_heads 不生效)",
                m.num_attention_heads, ma.q_rank, ma.kv_rank
            )
        } else if ma.qk_rope_dim > 0 {
            format!(
                "MLA:{} 头,Q 秩 {} / KV 秩 {} + {} RoPE{out}(head_dim 与 num_key_value_heads 不生效)",
                m.num_attention_heads, ma.q_rank, ma.kv_rank, ma.qk_rope_dim
            )
        } else {
            format!(
                "MLA:{} 头,Q 秩 {} / KV 秩 {}(NoPE){out}(head_dim 与 num_key_value_heads 不生效)",
                m.num_attention_heads, ma.q_rank, ma.kv_rank
            )
        });
    }
    if let Some(moe) = &m.moe {
        let dense = m.dense_ffn_layers();
        let pinned = moe
            .expert_format
            .map(|f| format!(",路由专家钉在 {}", f.label()))
            .unwrap_or_default();
        parts.push(if dense > 0 {
            format!(
                "MoE:{} 专家 × top-{} + 共享专家,前 {dense} 层是稠密 FFN{pinned}",
                moe.experts, moe.top_k
            )
        } else {
            format!(
                "MoE:{} 专家 × top-{} + 共享专家(intermediate_size 不生效){pinned}",
                moe.experts, moe.top_k
            )
        });
    }
    if let Some(sp) = &m.sparse_attn {
        let ix = sp.indexer.as_ref();
        let shared = ix.is_some_and(|i| i.share_every > 1 || i.skip_offset > 0);
        let kpool = ix
            .and_then(|i| i.kpool.then_some(i.compress))
            .map(|c| format!(",indexer 键池压缩 {c}"))
            .unwrap_or_default();
        if let Some(c) = m.csa2() {
            let kv = c
                .kv_layers
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join("/");
            parts.push(format!(
                "CSA2:压缩 KV 与 indexer 键在第 {kv} 层生成(压缩比 编码器 {} / 解码器 {}),indexer 在 {} 层,Reindex 层候选池 {},滑动窗口 {}",
                c.compress,
                c.decoder_compress,
                c.index_layers.len(),
                c.candidates,
                sp.window
            ));
        } else if shared {
            parts.push(format!(
                "稀疏注意力:预算 {} token,{} 层自带 indexer{kpool}",
                sp.budget_tokens,
                m.indexer_layers()
            ));
        } else {
            parts.push(format!("稀疏注意力:预算 {} token{kpool}", sp.budget_tokens));
        }
        let pinned_kv = m
            .csa2()
            .and_then(|c| c.kv_format)
            .map(|f| format!("(钉在 {},不随所选精度变)", f.label()))
            .unwrap_or_default();
        if !pinned_kv.is_empty() {
            parts.push(format!("KV 缓存{pinned_kv}"));
        }
    }
    if let Some(c) = &m.ced {
        parts.push(format!(
            "CED:前 {} 层编码器、后 {} 层解码器,prefill 时解码器只重放最后 {} 个 token",
            m.num_decoder_layers - c.decoder_layers,
            c.decoder_layers,
            c.replay_tokens
        ));
    }
    if let Some(e) = &m.engram {
        let layers = e
            .layers
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("/");
        parts.push(format!(
            "Engram:第 {layers} 层,表 {} {}({} × 每卡复制的 wkv)",
            fmt::bytes(e.table_format.mem_bytes(e.table_elems) as f64),
            if e.on_host {
                "在主机内存"
            } else {
                "常驻加速器"
            },
            e.wkv_out
        ));
    }
    if let Some(r) = &m.residual {
        parts.push(format!("门控残差:{} 分支 × 秩 {}", r.branches, r.rank));
    }
    if let Some(h) = &m.mhc {
        parts.push(format!("mHC:{} 条残差流", h.streams));
    }
    if let Some(p) = &m.ple {
        parts.push(format!("n-gram 嵌入投影:第 {} 层", p.layer));
    }
    if m.host_weight_elems > 0 {
        parts.push(format!(
            "n-gram 表 {} 在主机内存",
            fmt::bytes(m.host_weight_bytes(bits) as f64)
        ));
    }
    (!parts.is_empty()).then(|| format!("沿用起点模型(不可编辑):{}", parts.join(" · ")))
}

/// 系统表单单个字段。
fn system_field(
    ctx: &AppCtx,
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    get: fn(&NpuSpec) -> f64,
    setf: fn(&mut NpuSpec, f64),
) -> AnyView {
    let ctx_g = ctx.clone();
    let ctx_s = ctx.clone();
    num_field_view(
        label,
        min,
        max,
        step,
        false,
        move || {
            ctx_g
                .custom_system
                .get()
                .map(|s| format!("{}", get(&s)))
                .unwrap_or_default()
        },
        move |v| patch_system(&ctx_s, move |s| setf(s, v)),
        || None,
    )
    .into_any()
}

/// 系统编辑表单(名称固定显示「自定义系统」)。
#[component]
pub fn SystemEditor() -> impl IntoView {
    let ctx = use_context::<AppCtx>().expect("AppCtx 已注入");

    view! {
        <section class="panel panel--side editor">
            <h2 class="sidebar-title">"自定义系统"</h2>
            {system_field(&ctx, "flops_tflops", 1.0, 1e5, 1.0, |s| s.flops_tflops, |s, v| s.flops_tflops = v)}
            {system_field(&ctx, "mem_size_gb", 1.0, 1e5, 1.0, |s| s.mem_size_gb, |s, v| s.mem_size_gb = v)}
            {system_field(&ctx, "mem_bw_gib", 1.0, 1e5, 1.0, |s| s.mem_bw_gib, |s, v| s.mem_bw_gib = v)}
            {system_field(&ctx, "onchip_bw_gib", 1.0, 1e6, 1.0, |s| s.onchip_bw_gib, |s, v| s.onchip_bw_gib = v)}
            {system_field(&ctx, "icn_bw_gib", 1.0, 1e5, 1.0, |s| s.icn_bw_gib, |s, v| s.icn_bw_gib = v)}
            {system_field(&ctx, "icn_latency_us", 0.01, 1000.0, 0.01, |s| s.icn_latency_us, |s, v| s.icn_latency_us = v)}
            {system_field(&ctx, "eff_compute", 0.05, 1.0, 0.05, |s| s.eff_compute, |s, v| s.eff_compute = v)}
            {system_field(&ctx, "eff_mem", 0.05, 1.0, 0.05, |s| s.eff_mem, |s, v| s.eff_mem = v)}
            {system_field(&ctx, "eff_comm", 0.05, 1.0, 0.05, |s| s.eff_comm, |s, v| s.eff_comm = v)}
        </section>
    }
}

#[cfg(test)]
mod tests {
    use analyzer::model::models;
    use analyzer::Bits;

    use super::*;
    use crate::state::AppCtx;
    use analyzer::{analyze, Analysis};

    #[test]
    fn kv_heads_validation() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let (attn, kv) = (m.num_attention_heads, m.num_key_value_heads);
        assert!(!kv_heads_invalid(kv, attn));
        assert!(!kv_heads_invalid(attn, attn)); // 相等允许
        assert!(kv_heads_invalid(attn + 1, attn));
    }

    #[test]
    fn range_checks() {
        assert!(f64_in_range(0.05, 0.05, 1.0));
        assert!(f64_in_range(1.0, 0.05, 1.0));
        assert!(!f64_in_range(0.04, 0.05, 1.0));
        assert!(!f64_in_range(f64::NAN, 0.05, 1.0));
        assert!(!f64_in_range(f64::INFINITY, 0.05, 1e5));
    }

    /// 继承提示把起点模型里没有表单字段的结构都列出来(MLA、稠密首层、跨层共享的 indexer)。
    #[test]
    fn inherited_features_lists_mla_dense_layers_and_shared_indexer() {
        let bits = Bits::Bf16;
        let glm = models::get("zai-org/GLM-5.3").unwrap();
        let note = inherited_features(glm, bits).unwrap();
        assert!(
            note.contains("MLA:64 头") && note.contains("前 3 层是稠密 FFN"),
            "{note}"
        );
        assert!(note.contains("21 层自带 indexer"), "{note}");
        // Qwen4:每个全注意力层都自带 indexer,只报预算;全部层都是 MoE
        let q4 = models::get("Qwen/Qwen4-35B-A3B").unwrap();
        let note = inherited_features(q4, bits).unwrap();
        assert!(
            note.contains("intermediate_size 不生效") && !note.contains("MLA"),
            "{note}"
        );
        assert!(
            note.contains("预算 2048 token") && !note.contains("indexer"),
            "{note}"
        );
        // GLM-5.3-Flash:混合排布里的 MLA 是 NoPE、线性层是 KDA、indexer 键池压缩、mHC 残差
        let flash = models::get("zai-org/GLM-5.3-Flash").unwrap();
        let note = inherited_features(flash, bits).unwrap();
        for want in [
            "11 全 / 34 线性",
            "(KDA,门控低秩秩 128)",
            "KV 秩 512(NoPE",
            "前 3 层是稠密 FFN",
            "预算 2048 token,indexer 键池压缩 4",
            "mHC:4 条残差流",
        ] {
            assert!(note.contains(want), "缺少「{want}」:{note}");
        }
        assert!(
            !note.contains("RoPE") && !note.contains("门控残差:"),
            "{note}"
        );
        // Llama 没有任何继承项
        assert!(
            inherited_features(models::get("meta-llama/Llama-3.1-8B").unwrap(), bits).is_none()
        );
        // DeepSeek-V4.1-Flash:没有 KV 升维的 MLA + 分组低秩输出、钉死的 MXFP4 专家、CSA2(层表 / 压缩比 / 候选池 /
        // 滑动窗口 / 钉死的 KV 格式)、CED、Engram 表在主机、mHC
        let ds = models::get("deepseek-ai/DeepSeek-V4.1-Flash").unwrap();
        let note = inherited_features(ds, bits).unwrap();
        for want in [
            "没有 KV 升维;输出投影 8 组 × 1024 的分组低秩",
            "路由专家钉在 fp4+缩放",
            "CSA2:压缩 KV 与 indexer 键在第 2/8/14/20 层生成(压缩比 编码器 2 / 解码器 1)",
            "indexer 在 8 层,Reindex 层候选池 16384,滑动窗口 128",
            "KV 缓存(钉在 fp4+缩放,不随所选精度变)",
            "CED:前 20 层编码器、后 20 层解码器,prefill 时解码器只重放最后 128 个 token",
            "Engram:第 1/14 层,表 188.83 GiB 在主机内存(25600 × 每卡复制的 wkv)",
            "mHC:4 条残差流",
        ] {
            assert!(note.contains(want), "缺少「{want}」:{note}");
        }
        assert!(
            !note.contains("混合注意力") && !note.contains("RoPE"),
            "{note}"
        );
    }

    #[test]
    fn custom_template_equivalent_to_builtin() {
        // 进入自定义 → custom 生效且数值等于模板 → 分析结果一致
        let ctx = AppCtx::new();
        assert_eq!(ctx.model_key.get(), "meta-llama/Llama-3.1-8B");
        let builtin = analyze(
            &ctx.model(),
            &ctx.system(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();

        enter_custom_model(&ctx);
        assert!(ctx.custom_model.get().is_some());
        assert_eq!(ctx.model_key.get(), CUSTOM_SENTINEL);
        let custom = analyze(
            &ctx.model(),
            &ctx.system(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        assert_eq!(custom.ttft_ms, builtin.ttft_ms);
        assert_eq!(custom.tpot_ms, builtin.tpot_ms);

        // 切回内置
        on_model_change(&ctx, "meta-llama/Llama-3.1-8B");
        assert!(ctx.custom_model.get().is_none());
        assert_eq!(ctx.model_key.get(), "meta-llama/Llama-3.1-8B");
    }

    #[test]
    fn system_template_and_restore() {
        let ctx = AppCtx::new();
        assert_eq!(ctx.system_key.get(), "H100_GPU");
        enter_custom_system(&ctx);
        let s = ctx.custom_system.get().unwrap();
        assert_eq!(s.name, "自定义系统");
        assert_eq!(s.mem_bw_gib, 3400.0); // 模板拷贝自 H100

        patch_system(&ctx, |s| s.mem_bw_gib = 2000.0);
        assert_eq!(ctx.system().mem_bw_gib, 2000.0);

        on_system_change(&ctx, "H100_GPU");
        assert!(ctx.custom_system.get().is_none());
        assert_eq!(ctx.system().mem_bw_gib, 3400.0);
    }
}
