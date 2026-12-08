# LLM-Analyzer

## 1. 项目目标和意义

LLM-Analyzer 通过理论分析，评估模型在给定部署方式和负载下的吞吐上界与时延下界，并定位计算、访存和卡间通信中的性能瓶颈。推理服务工程师可据此确定算子和并行策略的优化重点，硬件架构师则可比较增加算力、提高 HBM 带宽或改进互连对目标负载的收益。
同时也可在给定模型结构、输入与输出长度、并发数、精度、单卡能力和并行布局时估算一批请求需要多少张卡、能否放进显存，以及用户要等多久才能看到首个和后续 token。

| 想回答的问题 | 查看哪些结果 |
|---|---|
| 首个 token 为什么慢？ | TTFT（ms）与 Prefill 算子耗时，检查矩阵乘、注意力和集合通信各占多久。 |
| 首 token 返回后，整批每秒还能产生多少 token？ | TPOT（ms/token）和首 token 后输出速度（tok/s），在 PD 分离时同时检查 KV 交接。 |
| 增加并发后受什么限制？ | 最重流水段的单卡权重与 KV（GiB）、HBM 带宽、有效算力，以及各段的单卡算子 Roofline。超容量点保留实际需求和失败原因。 |

每个点是一批同时到达、等长、单束解码的请求。部署扫描使用单批流水线调度和均衡专家路由，常规 Decode 取首末步平均，按最长上下文检查容量。队列、连续批处理、跨批次 PD 重叠、工作区、分配器预留和量化元数据均在模型范围之外。做实际容量规划时，应使用目标服务的流量、内存开销和实测效率校准输入。

## 2. 项目来源和参考说明

上游以 GenZ 发布，论文使用 ECHELON 名称。本项目的差分基准固定到提交 `bc2df484b9cf2d1cd9ea6c881afab3ac980a2a07`。模型与系统预设、CSV 图、单步 Prefill／Decode／Chunked、投机解码、能耗和并行搜索按该提交的可执行行为对照，保留 Python 的 `GenZ`、`Systems` 导入路径和 pandas 返回结构。源码使用 MIT 许可。[上游参考提交](https://github.com/astra-sim/GenZ-LLM-Analyzer/tree/bc2df484b9cf2d1cd9ea6c881afab3ac980a2a07) · [许可证](../LICENSE)

GenZ 论文讨论模型结构、服务优化和平台需求。ECHELON 论文进一步研究分布式推理中的计算、内存与互连技术。上游论文中的硬件验证针对其测试系统和负载。[GenZ 论文（arXiv:2406.01698）](https://arxiv.org/abs/2406.01698) · [ECHELON 论文（ICCAD 2026）](https://doi.org/10.1145/3831252.3834151)

本项目扩展了部署级分析，包括持久化模型和设备、Attention 与 MoE 独立分组、PD 两池与 KV 交接、MTP 预计轮数、混合精度及逐并发／流水段的单卡 Roofline。这些扩展按张量维度、容量、通信字节和端到端时间单独验算。[验证方法与基准](../VALIDATION.md)

## 3. 项目的理论支撑

**算子与单卡 Roofline。** 由张量维度计算乘加次数，计时表按每个 MAC 两次运算统计 FLOPs。逐张量应用权重、激活、KV 的字节宽度和驻留位置。解析算子耗时取计算、访存和通信三项时间的最大值，分别应用对应的效率。HBM 流量只累计实际片外访问。将同一流水段代表卡上的同名算子先求和，再计算下列指标。[Williams、Waterman 与 Patterson 的 Roofline 原始研究](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html)

| 指标 | 公式与单位 |
|---|---|
| 算术强度 I | FLOPs / HBM 字节，单位 FLOP/B |
| 单卡有效算力 | FLOPs / (耗时 ms × 10⁹)，单位 TFLOP/s |
| 硬件上限 | min(P, I × B / 10¹²)，P 为当前精度单卡峰值 TFLOP/s，B 为峰值 HBM 带宽 B/s。输入的 GiB/s 乘 2³⁰ 得到 B/s |
| 拐点与上限利用率 | 拐点为 P × 10¹² / B，单位 FLOP/B。有效算力除以该强度的硬件上限再乘 100，得到百分比 |

**KV 与并行分组。** 常规注意力的逻辑 KV 字节约为 `2 × 层数 × KV 头数 × head_dim × 上下文长度 × 批量 × KV 元素字节`，2 对应 K 与 V。每卡容量按实际层、头、上下文和副本切分，在各流水段中取权重加 KV 最大的一段。每段的 Attention 组大小为 TP × CP，专家组为 MoE TP × EP。自动布局取两者最小公倍数作为每段卡数，乘 PP 得到每池卡数。手工指定 Attention DP 时，每段卡数必须组成完整的专家组。

**GLM-5.3 示例。** 示例用 78 层、256 个路由专家和 64 个 KV 头描述目标结构。Attention TP4、CP1、MoE TP1、EP16、PP1 共用 16 张 910B3，每池有 4 个 Attention 副本和 1 个专家组。W4A8C8 按权重 0.5 B、激活和 KV 各 1 B 计量。每卡权重约 24.480 GiB，输入 1024、并发 16 时每个 Attention 副本处理 4 条请求，Prefill 每卡 KV 为 1.828125 GiB。该配置显式选择 FP16 计算口径，峰值使用示例的 **313 TFLOP/s**。两池采用相同布局的 PD 分离共需 32 张卡。以上是结构配置下的估算值。[可导入的 GLM 与 910B3 配置](../data/glm-5.3-w4a8c8-ascend-910b3.json)

**PD 与输出速度。** Prefill 完成时返回首 token。PD 分离将整批提示词的逻辑 KV 字节除以跨池有效总带宽，得到一次性交接时间。若输出 O 个 token，后续 O−1 个 token 分摊解码与交接时间。令 N 为并发数，整批首 token 后输出速度为 **N × 1000 / TPOT（ms/token）**，单位 tok/s，对应 `post_first_token_tok_s`。`throughput_tok_s` 按 N × O 除以整批端到端秒数计算。O = 1 时，TPOT 和首 token 后速度均为 JSON `null`，交接时间为 0。

**MTP。** 预测块串行提出 k 个额外候选，主模型一次验证多个位置。每个候选在前缀通过条件下的接受率为 p，满轮期望产出为 1 + p + … + pᵏ。内核按剩余输出预算缩短末轮，分别累计各验证宽度的期望轮数、计算量和耗时。预测块计入末段权重。实际提议时还计入预测块 KV 和跨池交接的末个隐藏状态。短输出保留预测块权重。同批请求间接受长度差异引起的调度损耗需要服务侧测量。

## 4. 项目架构

箭头表示调用或依赖方向。

```mermaid
flowchart TD
    Web["Streamlit 源码页面"] --> Py["GenZ.deployment / GenZ 兼容 API"]
    NB["Notebook / Python"] --> Py
    Py --> CLI["genz CLI / 常驻 JSONL"]
    Py --> Ext["PyO3 原生短调用"]
    CLI --> App["llm_analyzer · api::execute、目录与推理编排"]
    Ext --> App
    Ext --> Core["genz-core · 图、计时接口、解析公式与部署估算"]
    App --> Core
    App --> Adapters["适配器 · ASTRA / SCALE-Sim / AIConfigurator / CUDA"]
    Adapters --> Core
```

一次部署扫描的数据流如下。

1. 页面把模型名、设备名、并发点和布局交给公开的 `GenZ.deployment.deployment_sweep`。CLI 与 Python 使用同一个 JSON 命令 `deployment_sweep`。
2. 应用读取一次扩展目录快照，结合内置预设、别名及历史 GLM 精度默认值，构造解析后的模型和池设备。整条曲线共用这些值，其他进程可以继续导入或删除配置。
3. 内核在内存中分组、建图、调用 `Timing` 计时并汇总最重段的容量。默认 `Analytical` 直接计算，应用适配器负责外部进程、周期表、Chakra 文件与 SDK。
4. 返回值按并发排序。每个阶段的 `operators_ms` 提供耗时，`roofline_by_pp` 给出各段的 `flops`、`hbm_bytes`、`ms`、`intensity_flop_per_byte`、`effective_tflops`、`ceiling_tflops`、`roofline_utilization_pct`。阶段还返回 `ridge_flop_per_byte` 和硬件带宽斜率。页面按并发、阶段、流水段和算子选择绘图，通信项可在耗时图查看。Prefill 按批计量，Decode 按后续 token 均摊。

Rust 调用者可使用 `llm_analyzer::api::execute`、`graph::generate`、`analysis::analyze` 和 `inference::model`。CLI 支持文件、标准输入、`--json` 以及逐行返回 `ok` 或 `error` 的 `--stream`。主要 JSON 命令如下。

| 用途 | 命令 |
|---|---|
| 查询与维护配置 | `catalog`、`systems`、`config`、`npu`、`import_example`、`imported_catalog`、`import_catalog`、`delete_catalog` |
| 推理、部署、并行搜索 | `model`（默认）、`spec_prefill`、`spec_decode`、`deployment_sweep`、`parallelism`、`best`、`pareto`、`minimum` |
| 算子与报告 | `generate`、`components`、`operator`、`analyze`、`summary`、`simplify`、`breakdown`、`energy` |
| 设备与通信 | `precision`、`offload`、`factors`、`expected_tokens`、`collective`、`divide_npus_count`、`merge_hierarchy`、`network`、`astra`、`sdk` |

## 5. 目录结构说明

```text
LLM-Analyzer/
├── crates/genz-core/
│   ├── src/
│   │   ├── config.rs       模型、NPU、图参数和精度，公开数据字段在 schema.rs
│   │   ├── graph.rs        算子图与 CSV
│   │   ├── analysis.rs     形状、算子耗时与报告
│   │   ├── timing.rs       可注入的计时接口和解析实现
│   │   ├── network.rs      网络维度映射
│   │   ├── unit.rs         单位换算
│   │   ├── deployment.rs   资源池与并发扫描
│   │   └── deployment/     shared.rs 管布局与容量，profile.rs 管 Roofline，mtp.rs 管预计轮数
│   └── tests/              独立内核与内存计时后端验收
├── src/
│   ├── main.rs             CLI，稳定 JSON 分派在 api.rs
│   ├── presets.rs          内置配置与历史字段归一化
│   ├── registry.rs         持久化目录
│   ├── config.rs           名称解析与兼容结构
│   ├── deployment.rs       将目录快照转为部署扫描输入
│   ├── inference.rs        单步、投机推理与并行搜索
│   └── adapters/           Rust 外部计算、通信适配器
├── data/                   模型、设备、ASTRA 默认值与导入示例
├── bindings/               PyO3 稳定 ABI 扩展
├── python/
│   ├── GenZ/               Python 兼容入口与公开 deployment.py 接口
│   ├── Systems/            设备配置兼容入口
│   └── genz_adapters/      SDK worker、Chakra 转换脚本
├── Website/
│   ├── Home.py             Streamlit 首页，图片在同一目录
│   └── pages/              比较页与 5_Deployment.py 部署图表
├── notebook/               可执行示例
├── tests/                  CLI、部署与目录回归
├── scripts/                上游差分、前端和后端验收
├── Cargo.toml              Rust workspace
├── pyproject.toml          Python 依赖及构建后端
├── setup.py                编译并打包 CLI 与扩展
└── MANIFEST.in             源码包文件清单
```

已有架构的模型与设备可直接导入 JSON。调整内置预设时修改 `data/catalog.json` 或 `data/systems.json`，必要时更新 `scripts/export_catalog.py`。新增算子时同步更新内核图生成和算子分析。新增计时后端时实现 `Timing` 并在应用适配器注册。新增部署指标先在内核生成，再在 `Website/pages/5_Deployment.py` 做筛选、单位格式与绘图。

## 6. 项目编译指导

以下命令以仓库根目录为起点。Rust 复现环境为稳定版 rustc/Cargo 1.100.1 与系统链接器。代码使用 Rust 2024、let chains 和标准库文件锁。独立内核及 CLI 可在只有 Rust 的机器构建。完整 workspace 和 wheel 还需要 CPython 3.10 或更高版本及其构建环境，PyO3 以 CPython 3.10 稳定 ABI 为基线。

| 目标 | 构建命令 | release 产物与最小验证 |
|---|---|---|
| 独立内核 | `cargo build -p genz-core --release --locked` | `target/release/libgenz_core.rlib`，运行 `cargo test -p genz-core --locked` |
| CLI 与应用库 | `cargo build -p llm-analyzer --release --locked` | `target/release/genz` 和 `libllm_analyzer.rlib`，执行下方 GPT-2 请求 |
| 完整 workspace | `cargo build --release --workspace --locked` | 同时生成 PyO3 库（Linux 为 `target/release/libgenz_native.so`），可设 `PYTHONPATH="$PWD/python"` 做源码验证 |
| Python wheel | 在下方虚拟环境运行 `python -m build` | `dist/*.tar.gz` 和从该源码包构建的 `dist/*-cp310-abi3-*.whl`，内含平台 CLI、原生扩展与适配器脚本 |

```bash
cargo build -p llm-analyzer --release --locked
./target/release/genz --json '{"model":"gpt-2","stage":"prefill","input_tokens":128}' |
    python -c 'import json,sys; print(json.load(sys.stdin)["Latency"])'
```

默认 A100 40 GiB 配置返回约 **0.231904209 ms**。单独分发 CLI 时内置目录和导入示例已嵌入二进制。

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install build
python -m build
python -m pip install dist/*.whl
env -u GENZ_BIN python - <<'PY'
from pathlib import Path
import subprocess
import GenZ
from GenZ import _native, deployment
cli = Path(GenZ.__file__).with_name("_bin") / "genz"
print(_native.__file__)
assert subprocess.check_output([cli, "--import-example"]) == deployment.import_example()
PY
```

示例命令按 Linux/macOS shell 编写。Windows 的可执行文件为 `genz.exe`，wheel 中原生扩展为 `_native.pyd`。wheel 用于安装分析引擎，Web 和 Notebook 从源码目录运行。

## 7. 项目测试指导

**日常回归。** 在上面的 Python 环境安装前端依赖。若开发机已有自定义配置，可为验收指定空目录，使上游目录对照具有相同输入。

```bash
export GENZ_CATALOG_DIR="$(mktemp -d)"
cargo test -p genz-core --locked
cargo tree -p genz-core --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --release --workspace --locked
cargo build --release --workspace --locked
python -m pip install '.[website]'
PYTHONPATH="$PWD/python" python scripts/verify_frontends.py website
```

通过标准是 Rust 测试、格式和 Clippy 均成功，内核依赖树仅有序列化和 CSV 相关库。Web 检查从仓库外执行首页和五个子页，验证图片、示例、分组与显存、单 token、MTP、FP16 峰值，以及 Roofline 与耗时图的联动。

**上游差分。** 准备相邻的固定提交和能运行上游的 Python 解释器。以下命令对照目录、三阶段算子图、并行矩阵、pandas 表、数据类型、错误行为及短调用。成功标准包括脚本中的数值容差和中位耗时门槛。

```bash
export GENZ_REFERENCE="$(cd ../GenZ-LLM-Analyzer && pwd)"
git -C "$GENZ_REFERENCE" rev-parse --short=12 HEAD
python scripts/verify.py --reference "$GENZ_REFERENCE" --matrix --repeat 9
python scripts/verify.py --reference "$GENZ_REFERENCE" --parallel-matrix --repeat 5
python scripts/verify_python.py --reference "$GENZ_REFERENCE"
python scripts/verify_components.py --reference "$GENZ_REFERENCE"
```

**外部模拟器、硬件与 Notebook。** SCALE-Sim 用同一周期表比对算子维度和换算。AIConfigurator 用参考子模块和数据库比对 SOL。ASTRA 需配置真实模拟器与 Chakra，比较各 rank 周期。CUDA 实测需有 NVIDIA GPU 与对应 PyTorch，CPU 协议重放可单独检查调用和张量。Notebook 需安装 `.[notebook]` 并让 Jupyter 的 `python3` 内核加载当前包，含 ASTRA 的示例还需该后端。各项通过标准、命令、实测环境和历史基准见[测试与验证](../VALIDATION.md)。

## 8. 项目部署指导

**从源码启动。** 在仓库根目录激活虚拟环境并安装 `.[website]`。下例保存绝对路径，可从其他工作目录运行。本机模式从首页进入，局域网模式直接打开中文部署页。两个命令分别使用，默认端口为 8501。

```bash
python -m pip install '.[website]'
export GENZ_SOURCE="$PWD"
python -m streamlit run "$GENZ_SOURCE/Website/Home.py" --server.address 127.0.0.1 --server.port 8501
```

```bash
python -m streamlit run "$GENZ_SOURCE/Website/pages/5_Deployment.py" --server.address 0.0.0.0 --server.port 8501
```

本机打开 `http://127.0.0.1:8501`，局域网客户端使用服务器 IP。另开终端运行 `curl -fsS http://127.0.0.1:8501/_stcore/health`，应返回 `ok`。首页应显示框架概览图，部署页侧栏的“下载 JSON 示例”应返回可直接导入的示例。

**选择引擎与目录。** 默认安装使用 wheel 内的 CLI 和原生扩展。源码联调可设 `GENZ_BIN="$GENZ_SOURCE/target/release/genz"` 指定 Python 所用的 CLI，启动服务前设置生效。`GENZ_CATALOG_DIR` 指定存放 `catalog.json` 的目录，服务账号需要写权限。CLI 与 Web 指向同一目录即可共享条目。Linux 默认目录为 `${XDG_DATA_HOME:-$HOME/.local/share}/llm-analyzer`。升级时，若新目录尚无 `catalog.json`，程序会读取同级 `rust-genz` 目录的已有配置，首次新增或删除条目时将完整目录写入新位置。显式设置 `GENZ_CATALOG_DIR` 时直接使用指定目录。已导入的旧 GLM 示例会补齐默认 W4A8C8 与 FP16 计算口径。

**导入、同名替换与重启验收。** 用一个临时目录启动服务，避免验收更改已有配置。以下命令使用源码编译的 CLI，示例内容与 Web 下载逐字节相同。

```bash
export GENZ_CATALOG_DIR="$(mktemp -d)"
export GENZ_BIN="$GENZ_SOURCE/target/release/genz"
"$GENZ_BIN" --import-example > "$GENZ_CATALOG_DIR/example.json"
"$GENZ_BIN" --import "$GENZ_CATALOG_DIR/example.json"
"$GENZ_BIN" --list-imported
python -m streamlit run "$GENZ_SOURCE/Website/Home.py" --server.address 127.0.0.1
```

进入部署页，选择 `lab/Demo-Decoder` 和 `Lab-Accelerator`，记录 TTFT。停止并用同一命令重启服务，两项配置应仍可选择。也可在另一个使用相同环境变量的进程中查询和估算。

```python
from GenZ import deployment

rows = deployment.deployment_sweep(
    model="lab/Demo-Decoder", input_tokens=128, output_tokens=16, concurrency=[1, 4],
    prefill=dict(system="Lab-Accelerator", tp=1, ep=1, cp=1, pp=1),
)
print(rows[0]["ttft_ms"], rows[0]["tpot_ms"], rows[0]["post_first_token_tok_s"])
```

同名同配置重复导入会跳过，参数冲突会拒绝整批导入。替换自定义模型时，在页面“删除已导入配置”选择该模型并确认删除，修改示例中模型的层数，再上传并点击“导入配置”。相同设备会被跳过，新模型可沿用旧名称，曲线会按新层数重算。内置名称和别名受保护。完成验收后可用下列命令删除临时目录里的两个条目。

```bash
"$GENZ_BIN" --delete model 'lab/Demo-Decoder'
"$GENZ_BIN" --delete system 'Lab-Accelerator'
"$GENZ_BIN" --list-imported
```
