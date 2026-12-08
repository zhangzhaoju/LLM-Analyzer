use leptos::prelude::*;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartInit(id: &str, option: &JsValue) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartUpdate(id: &str, option: &JsValue) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartClear(id: &str) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartResize(id: &str) -> bool;
    #[wasm_bindgen(js_namespace = window)]
    fn rfChartDispose(id: &str) -> bool;
}

/// 图表面板:HTML 面板头(标题 / 说明 / 状态标签)+ ECharts 画布。
///
/// 标题与说明刻意**不**画进 canvas:canvas 里的文字不能换行、字体受 ECharts 限制、
/// 打印时还得整套换色,而且与指标卡的排版是两套。option 为已序列化的
/// ECharts option(serde_wasm_bindgen::to_value)。id 必须页面唯一。
///
/// 组件设计为**常驻**:option 为 `None`(分析出错)时不清毁实例,只清空画布并在原位
/// 显示一行注记;恢复后同一实例接着增量更新。初次挂载即渲染;option 变化走
/// rfChartUpdate(不重建实例);只有组件卸载才 dispose;窗口 resize 转发给图表。
#[component]
pub fn EChart(
    id: String,
    /// 画布的可访问名称(读屏器朗读;canvas 本身没有可读文本)
    label: &'static str,
    /// 面板头标题
    title: &'static str,
    /// 面板头说明行(精度 / 峰值 / 容量状态等,随配置变化);空串时不占位
    sub: Memo<String>,
    /// 面板头右侧的状态标签 `(文案, 是否警示)`;None 或空文案不渲染
    /// (分析出错时没有「容量内 / 超出」可说,文案为空)
    #[prop(default = None)]
    pill: Option<Memo<(String, bool)>>,
    option: Memo<Option<JsValue>>,
) -> impl IntoView {
    let effect_id = id.clone();
    let resize_id = id.clone();
    let dispose_id = id.clone();

    // 首次运行先尝试 update,失败(尚未 init)则 init;后续变化增量更新。
    // Effect 在视图挂载到 DOM 后首拍运行,保证 init 时元素已存在。
    // 组件常驻,这个 Effect 只创建一次:改参不会 dispose / 重建实例。
    Effect::new(move |_| {
        // option 为 None(分析出错)时清空画布(实例保留,见下方注记)
        let Some(opt) = option.get() else {
            let _ = rfChartClear(&effect_id);
            return;
        };
        if !rfChartUpdate(&effect_id, &opt) {
            let _ = rfChartInit(&effect_id, &opt);
        }
    });

    // 窗口 resize → 图表 resize
    let handle = window_event_listener(leptos::ev::resize, move |_| {
        let _ = rfChartResize(&resize_id);
    });

    on_cleanup(move || {
        handle.remove();
        let _ = rfChartDispose(&dispose_id);
    });

    view! {
        <section class="panel">
            <header class="panel-head">
                <div class="panel-titles">
                    <h2 class="panel-title">{title}</h2>
                    {move || {
                        let s = sub.get();
                        (!s.is_empty()).then(|| view! { <p class="panel-sub">{s}</p> })
                    }}
                </div>
                {move || {
                    pill.as_ref()
                        .map(|m| m.get())
                        .filter(|(text, _)| !text.is_empty())
                        .map(|(text, warn)| view! { <span class="pill" class:pill-warn=warn>{text}</span> })
                }}
            </header>
            <div class="chart-wrap">
                <div class="chart" id=id role="img" aria-label=label></div>
                {move || option.get().is_none().then(|| view! {
                    <p class="chart-empty" role="status">"参数无效,暂无图表"</p>
                })}
            </div>
        </section>
    }
}
