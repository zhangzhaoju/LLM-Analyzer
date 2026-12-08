// web 是 cdylib,没有外部 crate 依赖它的 rlib:模块一律私有,pub 只对外暴露 mount。
mod app;
mod charts;
mod clipboard;
mod echart;
mod editors;
mod fmt;
mod panels;
mod presets;
mod state;
mod summary;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn mount() {
    leptos::mount::mount_to_body(app::App);
}

/// 非 wasm 目标没有 DOM,不挂载。保留一个空的同名入口只是为了引用到 `App`:
/// 模块都是私有的,主机测试 / clippy 下若没有任何 pub 项碰到 `App`,
/// 整条视图链都会被 dead_code 判成死代码。
#[cfg(not(target_arch = "wasm32"))]
pub fn mount() {
    let _ = app::App;
}

#[cfg(test)]
mod tests {
    use analyzer::model::models;
    use analyzer::npu::systems;
    use analyzer::{analyze, Analysis, Bits};

    #[test]
    fn analyzer_runs_on_host() {
        // wasm 之外先验证链接
        let r = analyze(
            models::get("meta-llama/Llama-3.1-8B").unwrap(),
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
        assert!(r.ttft_ms > 0.0);
    }

    /// style.css 的 @font-face 用到的每一款字体,都必须随仓库分发它的许可原文(SIL OFL 1.1)。
    ///
    /// OFL 的条件就是「分发字体时附带许可」;新增字体家族却忘了放 OFL.txt 时这里会失败。
    /// 同时检查 assets/fonts/ 下的每个 woff2 都属于一个已登记许可的家族。
    #[test]
    fn every_bundled_font_ships_its_license() {
        const CSS: &str = include_str!("../assets/style.css");
        /// (font-family, 许可文件)
        const LICENSES: &[(&str, &str)] = &[
            ("IBM Plex Sans", "OFL-IBM-Plex.txt"),
            ("IBM Plex Mono", "OFL-IBM-Plex.txt"),
            ("Chakra Petch", "OFL-Chakra-Petch.txt"),
        ];
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/fonts");

        let families: std::collections::BTreeSet<String> = CSS
            .lines()
            .filter_map(|line| line.split_once("font-family:"))
            .map(|(_, rest)| rest.trim())
            // 只取 @font-face 里的字面量家族名,跳过 var(--font-*) 的引用
            .filter(|rest| rest.starts_with('"'))
            .filter_map(|rest| rest.split('"').nth(1))
            .map(str::to_string)
            .collect();
        assert_eq!(families.len(), 3, "{families:?}");

        for family in &families {
            let (_, file) = LICENSES
                .iter()
                .find(|(f, _)| f == family)
                .unwrap_or_else(|| panic!("{family} 没有登记许可文件"));
            let text =
                std::fs::read_to_string(dir.join(file)).unwrap_or_else(|e| panic!("{}: {e}", file));
            assert!(
                text.contains("SIL OPEN FONT LICENSE Version 1.1"),
                "{file} 不是 OFL 1.1 的许可原文"
            );
        }

        // 文件名以家族名的 kebab-case 开头(ibm-plex-mono-latin-400-normal.woff2 …)
        for entry in std::fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            if !name.ends_with(".woff2") {
                continue;
            }
            assert!(
                families
                    .iter()
                    .any(|f| name.starts_with(&f.to_lowercase().replace(' ', "-"))),
                "{name} 不属于任何已登记许可的字体家族"
            );
        }
    }

    /// 随仓库分发的 ECharts 压缩产物必须附带它的许可原文(Apache-2.0 §4:分发时附带许可与 NOTICE)。
    ///
    /// `assets/js/echarts.min.js` 与 npm `echarts@5.6.0` 的 `dist/echarts.min.js` 逐字节相同;
    /// 许可文件镜像自同一个 npm 包,保持包内的相对布局 —— LICENSE 的附录引用 `/licenses/LICENSE-d3`
    /// (ECharts 内嵌了 d3 的 BSD-3 代码)。index.html 用 `rel="copy-dir"` 整目录拷贝 `assets/js`,
    /// 这些文件因此随构建产物一起发布。
    ///
    /// 版本串同时校验 bundle 与两份 README:升级 ECharts 时这里会把忘了同步的 README 一起拦下来。
    /// 注意 bundle 里还有 zrender 自己的 `version:"5.6.1"`(比 ECharts 高一个补丁号),不要认错。
    #[test]
    fn vendored_echarts_ships_its_license_texts() {
        const VERSION: &str = "5.6.0";
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");

        let bundle =
            std::fs::read_to_string(assets.join("js/echarts.min.js")).expect("echarts.min.js");
        assert!(
            bundle.contains(&format!("version=\"{VERSION}\"")),
            "bundle 里找不到 ECharts {VERSION} 的版本串:升级了 ECharts 却没更新这里?"
        );

        let dir = assets.join("js/echarts-license");
        let text = |rel: &str| {
            std::fs::read_to_string(dir.join(rel)).unwrap_or_else(|e| panic!("{rel}: {e}"))
        };
        let license = text("LICENSE");
        assert!(
            license.contains("Apache License") && license.contains("Version 2.0, January 2004")
        );
        assert!(
            license.contains("/licenses/LICENSE-d3"),
            "LICENSE 附录应指向 d3 的 BSD 许可"
        );
        // d3 的 BSD-3 原文(文件里不出现 "BSD" 字样):版权行 + 第三条「不得用作者名背书」
        let d3 = text("licenses/LICENSE-d3");
        assert!(
            d3.contains("Copyright 2010-2016 Mike Bostock")
                && d3.contains("Neither the name of the author"),
            "LICENSE-d3 不是 d3 的 BSD-3 许可原文"
        );
        let notice = text("NOTICE");
        assert!(notice.contains("Apache ECharts") && notice.contains("Apache Software Foundation"));

        // 许可是跟着构建产物走的:靠 index.html 整目录拷贝 assets/js
        let html = include_str!("../index.html");
        assert!(
            html.contains("rel=\"copy-dir\"") && html.contains("assets/js"),
            "index.html 应继续整目录拷贝 assets/js,否则 echarts-license 不会进 dist"
        );

        let readmes = [
            ("README.md", include_str!("../../../README.md")),
            ("README.zh-CN.md", include_str!("../../../README.zh-CN.md")),
        ];
        for (name, text) in readmes {
            assert!(
                text.contains(&format!("ECharts {VERSION}")),
                "{name} 应写明 ECharts {VERSION}"
            );
            assert!(
                text.contains("echarts-license"),
                "{name} 应写明许可文件的位置"
            );
        }
    }

    /// 上游 GenZ-LLM-Analyzer 的 MIT 声明必须随源码树与构建产物一起分发。
    ///
    /// `crates/analyzer` 是 GenZ 的移植(衍生作品):MIT 要求副本附带版权声明与许可原文。
    /// 仓库根的 LICENSE-GenZ 是唯一真源(逐字拷贝自上游),`index.html` 用 `rel="copy-file"`
    /// 把它拷进 dist;两份 README 的「许可与致谢」指向它。少任何一环这里都会失败。
    #[test]
    fn upstream_genz_license_ships_with_source_and_dist() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text = std::fs::read_to_string(root.join("LICENSE-GenZ")).expect("LICENSE-GenZ");
        assert!(
            text.starts_with("MIT License\n"),
            "LICENSE-GenZ 应是上游 MIT 原文"
        );
        assert!(
            text.contains("Copyright (c) 2024 Multifidelity Roofline Analysis"),
            "应保留上游的版权行"
        );
        assert!(text.contains("Permission is hereby granted, free of charge"));

        let html = include_str!("../index.html");
        assert!(
            html.contains("rel=\"copy-file\"") && html.contains("LICENSE-GenZ"),
            "index.html 应把 LICENSE-GenZ 拷进构建产物"
        );
        let readmes = [
            ("README.md", include_str!("../../../README.md")),
            ("README.zh-CN.md", include_str!("../../../README.zh-CN.md")),
        ];
        for (name, readme) in readmes {
            assert!(
                readme.contains("LICENSE-GenZ"),
                "{name} 的许可一节应指向 LICENSE-GenZ"
            );
        }
    }
}
