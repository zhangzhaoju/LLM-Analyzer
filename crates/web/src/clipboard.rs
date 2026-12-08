//! 剪贴板:调用 `assets/js/glue.js` 里的 `window.rfCopyText`。
//!
//! 沿用 `echart.rs` 已有的 wasm_bindgen FFI 模式 —— 不引入
//! web-sys / js-sys / gloo-timers 等依赖,保持依赖面为零。
//! 回调用 wasm-bindgen 自带的 `Closure::once_into_js`(一次性闭包,调用后自动释放)。

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = window)]
    fn rfCopyText(text: &str, done: &JsValue);
}

/// 复制纯文本到剪贴板,**真实结果**经 `done(ok)` 异步回传。
///
/// `ok` 只在确实写入了时为 `true`:异步 Clipboard API 兑现,或同步回退
/// (`execCommand`)返回成功;两条路都失败才回传 `false`。
/// UI 据此提示「已复制」或「复制失败」—— 不再把「已发起」当成「已成功」。
/// 回调恰好被调用一次。
#[cfg(target_arch = "wasm32")]
pub fn copy_text(text: &str, done: impl FnOnce(bool) + 'static) {
    let done = wasm_bindgen::closure::Closure::once_into_js(done);
    rfCopyText(text, &done);
}

/// 非 wasm 目标没有剪贴板:恒回传失败。
/// 仅为让调用方在主机测试(`cargo test -p web`)下可编译,行为上等价于「两条路都失败」。
#[cfg(not(target_arch = "wasm32"))]
pub fn copy_text(text: &str, done: impl FnOnce(bool) + 'static) {
    let _ = text;
    done(false);
}
