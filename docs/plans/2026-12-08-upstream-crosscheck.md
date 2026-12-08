# upstream(`zhangzhaoju/rust_genz`,已改名 LLM-Analyzer)代码分析与两套核心交叉验证

日期:2026-12-08
背景:用户把 `https://github.com/zhangzhaoju/rust_genz.git` 设为 `upstream`,要求分析其代码、看如何合并。
`upstream/main` = `043cfa0`(2026-12-07 21:10,zhangzhaoju),与本仓库的 `main` **没有共同祖先**(5 个提交的独立历史,
首提交 2026-12-04「Rust impl」,比本仓库的首提交晚一天)。用户选的是「先做两核交叉验证,再决定怎么合」。

## 1. upstream 是什么

同一作者并行写的**另一套 GenZ Rust 实现**,定位是「整份 GenZ 的 Rust 替代」而不是浏览器工具:

| 目录 | 内容 | 规模 |
|---|---|---|
| `crates/genz-core` | 分析内核:`config` / `graph`(按 GenZ 的 CSV `Layer` 记录建图)/ `analysis`(逐算子计时 + Roofline)/ `timing`(可注入计时后端)/ `network` / `deployment`(资源池、并发扫描、PD 两池、MTP 期望轮数)| 2.7k 行 |
| `src/`(根 crate `llm-analyzer`,bin `genz`) | CLI:约 30 个 JSON 命令(`model` / `deployment_sweep` / `parallelism` / `best` / `pareto` / `minimum` / `analyze` / `energy` …),持久化目录 `registry`、适配器(ASTRA-sim / SCALE-Sim / AIConfigurator / CUDA 契约)| 2.2k 行 |
| `bindings` | PyO3(stable ABI cp310)原生短调用 | 0.4k 行 |
| `python/GenZ`、`python/Systems` | 与原 Python 包**同导入路径、同 pandas 返回结构**的兼容层,经常驻 `genz` 进程(JSONL)转发到 Rust | 3.8k 行 |
| `Website/` | Streamlit(首页 + 5 页,含部署扫描图)| — |
| `notebook/` | 15 个示例 | — |
| `scripts/verify*.py` | 与 GenZ Python(`bc2df48`,与本仓库 parity 同一参考提交)的差分验证:两组矩阵各 258 个数值一致、516 个完整对照 | — |
| `data/catalog.json` | GenZ `default_models.py` 导出的 **88 个模型**配置 + 234 个别名;`systems.json` **13 款**(GenZ 的表,没有昇腾)| — |

模型空间是 GenZ 原生的那套:MHA / GQA / SWA / MoE / Mamba(含周期层表),**没有** MLA / DSA、GDN / KDA、
Qwen4 稀疏注意力、CED / CSA2 / Engram、mHC;GLM-5.3 只作为「78 层 + 256 专家 + 64 KV 头」的导入示例(按 GQA + MoE 计)。
它的长处是本仓库没有的:DP / CP / EP / PP 并行分组、PD 分离与 KV 交接、MTP 投机、并行搜索 / Pareto / 最小卡数、能耗、
Python 与 CLI 入口、外部仿真器适配器。

两个内核的代码没有任何共享(它 serde + JSON 记录驱动,本仓库 `ModelConfig → Vec<Op>` 强类型 + 精确有理数字节)。

## 2. Git 层面试合并(`git merge --allow-unrelated-histories`,在临时 worktree 里做,已撤销)

- 134 个文件里只有 5 个根文件冲突(add / add):`Cargo.toml`、`Cargo.lock`、`LICENSE`、`README.md`、`.gitignore`;其余 129 个全是纯新增。
- 手工合并后(根 crate 保留 upstream 的 `llm-analyzer` 包 + workspace,`members` 加上 `crates/analyzer`、`crates/web`,
  保留 `[workspace.package]`,重生成 `Cargo.lock` = 211 个包):本机 `cargo check --workspace --all-targets` 通过、
  `cargo test --workspace` **241 项全过**(本仓库 213 + upstream 28)、`cargo clippy --workspace --all-targets -- -D warnings` 零警告。
- `LICENSE`:upstream 的就是 GenZ 的 MIT 文本,与本仓库 `LICENSE-GenZ` 逐字相同 → 合并时保留本仓库的 `LICENSE` 即可。
- release profile 冲突:本仓库 `opt-level = "z"` + `lto = true`(为 wasm 体积),upstream `overflow-checks = true`。
  实测 wasm:用 upstream 的 profile 696,463 B(+34%);给 web 单开 `[profile.web-release] inherits = "release"` + `opt-level = "z"` + `lto = true`,
  `trunk build --release --cargo-profile web-release`(Trunk 0.22.2 支持)→ 524,465 B(比现在的 518,195 B 多 6 KB,来自 overflow-checks)。
- 因为合并提交以 `upstream/main` 为第二父,合并后 `git push upstream main` 是**快进**,不需要 force。
- CI 需跟着改:`cargo test --workspace` / clippy 会带上 `bindings`(PyO3,需要 CPython ≥ 3.10);`trunk build --release` 加 `--cargo-profile`。

## 3. 两套核心交叉验证(2026-12-08)

方法:upstream 在 `/tmp/rust_genz_main`(detached worktree)里 `cargo build --release -p llm-analyzer --locked`,用它的 `genz --json`
跑 `model` 命令(`Bb = 1`、`system_eff = 1`、`bits` 同名,fp32 → GenZ 的 `f32`):prefill 的 `Latency` 对 TTFT、decode 的 `Latency` 对 TPOT、
`model_profiling = true` 的 summary 对权重 / KV。本仓库这边用一个只依赖 `analyzer` 的小程序(`/tmp/roofline_xcheck/ours`)对同一组
cases 调 `analyze`。两边的硬件表是同一份 GenZ 数据(13 款共有)。

### 3.1 GenZ parity 的 28 组

| 指标 | 结果 |
|---|---|
| TTFT | 28 组全部一致到 1e-7 以内(最大 \|Δ\| < 0.0001%)|
| TPOT | 最大 \|Δ\| **0.0098%**(Llama-3.2-1B · TPUv5e),其余 ≤ 0.003% |
| 每卡权重 | upstream 不带 `model_profiling` 的 summary = 本仓库(含未 tie 的 lm_head,逐值相同);带 `model_profiling` 时 = GenZ fixture 的 tie 口径(少一份 lm_head)—— 它复现了 GenZ 的这个口径,本仓库的 parity 测试一直在补偿这 1,002 MiB |
| 每卡 KV | 28 组逐值相同 |

TPOT 的残差全部来自一个约定:**GenZ / upstream 把 decode 的 `classifier`(lm_head)当作 ALL_OFF —— w + a + o 全走片外带宽**,
本仓库把 a / o 放片上。Llama-3.1-8B · A100:0.480021 ms 对 0.479913 ms,差 0.000108 ms/步,随 batch × (D + V) × 字节放大
(b64 · fp32 时 0.06%)。其余算子(QKV / OutProj / up+gate / down / Logit & Attend Pre / Suf)逐算子时间完全相同。

### 3.2 随机矩阵 240 组(10 个共有模型 × 13 款硬件 × 精度 × TP × batch × 上下文)

- 46 组 upstream 拒绝执行:权重 + KV 超过单卡容量时它按 GenZ 的行为报错(除非 `model_offload`),本仓库照常算并标 OOM —— 设计差异,不是错误。
- 其余 194 组(修正下一条之后):TTFT 最大 \|Δ\| **0.00000%**、TPOT 最大 \|Δ\| **0.059%**(全是上面的 lm_head 约定)、
  每卡权重逐值相同、KV 逐值相同 —— 除了 `output_tokens = 0` 的边角:本仓库按「至少 1 个 decode 步」计(`analyze.rs` 里 `max(1)`),
  每序列多 1 个 token 的 KV,b64 时 8 MiB。
- **发现并修掉本仓库的一个错**:`Qwen/Qwen2.5-32B` 的头数写成了 64,官方 `config.json` 是 **40 个头**(隐维 5120 = 40 × 128,
  head_dim 未显式给出),GenZ 目录是对的。影响:参数量多算 2,013,265,960(34.8B → 32.8B,+6.1% 权重),TTFT 偏高 1.4%–27.5%
  (注意力占比高的长上下文差得最多),TPOT 偏高 2.2%–6.3%。GenZ parity 矩阵不含这个模型,所以一直没测出来。
  修正后 22 组 Qwen2.5-32B 的 TTFT 与 upstream 逐值相同、TPOT 差 ≤ 0.017%;新增单测 `qwen25_32b_matches_official_config`
  钉住官方配置与 32,762,757,120 的参数量;两份 README 的目录行改为 32.8 B / 40 / 8。
- 其余 9 个共有模型的表项(hidden / 头 / KV 头 / head_dim / 中间维 / 层数 / 词表)与 GenZ 目录逐项相同;Qwen2.5-7B / 14B 另与官方 config 核对过。

## 4. 合并方案(2026-12-08 已按 A 执行:分支 `feat/merge-upstream`,055be8f)

| 方案 | 做法 | 代价 / 风险 | 结论 |
|---|---|---|---|
| A 单仓共存(已采用) | `git merge --allow-unrelated-histories upstream/main`,两套核心并列(`crates/analyzer` + `crates/web` 与 `crates/genz-core` + CLI + Python + Streamlit);只合 5 个根文件,web 用 `web-release` profile;upstream 的目录原样保留,README / LICENSE 以本仓库为主 | 低:试合并与正式合并都验证能编译、测试全过;README 加了「两套分析器」一节,CI 加了 PyO3(`--workspace` 自然覆盖)与 CLI 冒烟 | **用户选择:以 Web 应用为主,合入 upstream** |
| B 统一核心 | 把本仓库 16 个模型的算子建模(MLA / GDN / MoE / 稀疏注意力 / CED …,`model.rs` 约 9k 行)移植进 `genz-core` 的图模型,或让 Web 改用 `genz-core` | 高:两边数据模型完全不同,相当于重写 + UI 数据层改造;而且两边在共有模型上已逐值一致,统一的核心收益只是「一套代码」 | 不建议现在做;先共存,再看哪一边长期承载新架构 |
| C 保持两仓 | 不合并代码,把本次的交叉验证脚本固定成工具(需要 upstream 的 `genz` 二进制),每次加共有模型时跑一遍 | 最低;代价是两处维护模型表 | **默认选它**,与 A 不冲突(以后随时可合)|

## 5. 复现

```bash
# upstream 的 CLI(detached worktree,不碰本仓库的工作区)
git worktree add --detach /tmp/rust_genz_main upstream/main
CARGO_TARGET_DIR=/tmp/rust_genz_target cargo build --release --manifest-path /tmp/rust_genz_main/Cargo.toml -p llm-analyzer --locked
# 本仓库这边的驱动:只依赖 analyzer,读 cases JSON、输出 ttft / tpot / 权重 / KV
#   /tmp/roofline_xcheck/ours(Cargo.toml 里 analyzer = { path = ".../crates/analyzer" })
python3 /tmp/roofline_xcheck/xcheck.py /tmp/rust_genz_target/release/genz <cases.json> <ours.json>
```

`/tmp` 下的产物没了要重建;`xcheck.py` 对每个 case 调 3 次 `genz`(prefill / decode / profiling)。
