use analyzer::model::models;
use analyzer::npu::systems;
use analyzer::{analyze, Analysis, AnalysisError, Bits, ModelConfig, NpuSpec, Report};
use leptos::prelude::*;

/// 全局应用状态,在 App 根 provide_context 注入。
#[derive(Clone)]
pub struct AppCtx {
    pub model_key: RwSignal<&'static str>,
    pub system_key: RwSignal<&'static str>,
    /// Some 时覆盖 model_key(Task 14 自定义模型用)。
    pub custom_model: RwSignal<Option<ModelConfig>>,
    /// Some 时覆盖 system_key(Task 14 自定义系统用)。
    pub custom_system: RwSignal<Option<NpuSpec>>,
    pub batch: RwSignal<u64>,
    pub in_len: RwSignal<u64>,
    pub out_len: RwSignal<u64>,
    pub tp: RwSignal<u32>,
    pub bits: RwSignal<Bits>,
}

/// 默认模型:优先 8B,否则静态表首项。
fn default_model_key() -> &'static str {
    let all: Vec<_> = models::all().collect();
    assert!(!all.is_empty(), "models 静态表不能为空");
    all.iter()
        .find(|m| m.name == "meta-llama/Llama-3.1-8B")
        .map(|m| m.name)
        .unwrap_or(all[0].name)
}

/// 默认系统:优先 H100,否则静态表首项。
fn default_system_key() -> &'static str {
    let all: Vec<_> = systems::all().collect();
    assert!(!all.is_empty(), "systems 静态表不能为空");
    all.iter()
        .find(|s| s.name == "H100_GPU")
        .map(|s| s.name)
        .unwrap_or(all[0].name)
}

impl Default for AppCtx {
    fn default() -> Self {
        Self::new()
    }
}

impl AppCtx {
    pub fn new() -> Self {
        Self {
            model_key: RwSignal::new(default_model_key()),
            system_key: RwSignal::new(default_system_key()),
            custom_model: RwSignal::new(None),
            custom_system: RwSignal::new(None),
            batch: RwSignal::new(8),
            in_len: RwSignal::new(2048),
            out_len: RwSignal::new(256),
            tp: RwSignal::new(1),
            bits: RwSignal::new(Bits::Bf16),
        }
    }

    /// 当前生效的模型(自定义优先)。
    pub fn model(&self) -> ModelConfig {
        self.custom_model
            .get()
            .unwrap_or_else(|| *models::get(self.model_key.get()).expect("model_key 在静态表内"))
    }

    /// 当前生效的系统(自定义优先)。
    pub fn system(&self) -> NpuSpec {
        self.custom_system
            .get()
            .unwrap_or_else(|| systems::get(self.system_key.get()).expect("system_key 在静态表内"))
    }

    /// 分析结果 Memo:Err(AnalysisError) → 中文字符串。
    pub fn report(&self) -> Memo<Result<Report, String>> {
        let ctx = self.clone();
        Memo::new(move |_| {
            let m = ctx.model();
            let s = ctx.system();
            let a = Analysis {
                batch_size: ctx.batch.get(),
                input_tokens: ctx.in_len.get(),
                output_tokens: ctx.out_len.get(),
                tp: ctx.tp.get(),
                bits: ctx.bits.get(),
            };
            analyze(&m, &s, &a).map_err(|e| err_zh(&e))
        })
    }
}

fn err_zh(e: &AnalysisError) -> String {
    match e {
        AnalysisError::InvalidConfig { field, reason } => {
            format!("参数无效:字段「{field}」— {reason}")
        }
        AnalysisError::Overflow { field } => {
            // 不只说「过大」:溢出也可能来自算力 / 效率过小(耗时被除成 inf)
            format!("计算溢出:字段「{field}」超出可表示范围,请减小规模或调高芯片算力 / 效率")
        }
    }
}
