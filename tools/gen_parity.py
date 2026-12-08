#!/usr/bin/env python3
"""GenZ parity fixture 生成器(尽力而为,需网络安装 GenZ)。

对一组配置矩阵调用 GenZ 的 prefill_modeling / decode_modeling,输出:
  - crates/analyzer/tests/fixtures/parity.json  (人读/审计用)
  - crates/analyzer/tests/fixtures/parity_data.rs (Rust 零依赖测试直接 include!)

口径说明(与 crates/analyzer/tests/parity.rs 保持同步):
  - system_eff=1;decode 一律 Bb=1(GenZ beam 参数默认 4,必须显式置 1)。
  - ttft_ms = prefill_modeling(...)["Latency"](单位 ms)
  - tpot_ms = decode_modeling(..., Bb=1)["Latency"](单位 ms,即每 token 延迟)
  - weights_mb / kv_mb 取自 model_profiling=True 的 summary_table
    ("Total Weights (MB)" / "KV Cache (MB)"),MB = 2^20 字节,
    且为 **TP 分片后每卡** 的口径(GenZ 内存检查即按此与单卡容量比较),
    与 Rust Report::weight_bytes / kv_bytes(每卡)对齐,但注意:
    GenZ 的 Total Weights 按 tied-embedding 口径 **不含 lm_head/classifier**,
    而 Rust 计入未 tie 的 V×D 权重(TP 下按 vocab 分片),换算:
      rust_weight_bytes == weights_mb * 2^20 + ceil(V/tp)*D*bytes_per_elem

用法:
  python3 tools/gen_parity.py            # 默认输出到 repo 相对路径
  GENZ_PYTHON=/tmp/genz_venv/bin/python python3 tools/gen_parity.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXDIR = REPO / "crates" / "analyzer" / "tests" / "fixtures"

# 配置矩阵:模型名必须是 GenZ MODEL_DICT 里的确切名字。
# (model, system, bits, tp, batch, input, output)
#
# bits 一律写 Rust 侧的名字(RUST_BITS 会翻译成 GenZ 侧的名字再调用),
# 这样 fixture 与 crates/analyzer/tests/parity.rs 的 bits_from_str 口径一致。
# int4 / int8 / fp32 这几行是刻意加的:sub-byte 精度下每元素字节数 < 1,
# 早期实现把它截断成 0 字节,bf16/fp8 的金标准**测不出来**。
MATRIX = [
    ("meta-llama/llama-3.1-8b", "A100_80GB_GPU", "bf16", 1, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "A100_80GB_GPU", "bf16", 2, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "A100_80GB_GPU", "bf16", 4, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "A100_80GB_GPU", "bf16", 8, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "bf16", 1, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "bf16", 2, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "bf16", 4, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "bf16", 8, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "fp8", 1, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "int8", 1, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "int4", 1, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "int4", 8, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "A100_80GB_GPU", "fp32", 1, 1, 2048, 256),
    ("meta-llama/llama-3.1-8b", "H100_GPU", "bf16", 1, 8, 4096, 512),
    ("meta-llama/llama-3.1-8b", "GH200_GPU", "bf16", 8, 1, 8192, 1024),
    ("meta-llama/llama-3.1-70b", "H100_GPU", "bf16", 8, 1, 2048, 256),
    ("meta-llama/llama-3.1-70b", "H100_GPU", "bf16", 8, 1, 8192, 1024),
    ("meta-llama/llama-3.1-70b", "GH200_GPU", "bf16", 8, 1, 4096, 512),
    ("meta-llama/llama-3.1-70b", "H100_GPU", "int4", 8, 1, 2048, 256),
    ("mistralai/mistral-7b", "MI300X", "bf16", 1, 1, 2048, 256),
    ("mistralai/mistral-7b", "MI300X", "bf16", 8, 1, 4096, 512),
    ("qwen/qwen2.5-7b", "H100_GPU", "bf16", 1, 1, 2048, 256),
    ("qwen/qwen2.5-7b", "A100_80GB_GPU", "bf16", 4, 1, 4096, 512),
    ("qwen/qwen2.5-7b", "H100_GPU", "int4", 4, 1, 4096, 512),
    # TP 不整除 KV 头数(Hkv=4 配 TP 8):每卡留 ⌈4/8⌉=1 个头,是均分值的 2 倍。
    # 其余各行的 TP 都整除 Hkv,这一行专门钉住 ceil 分片的每卡显存口径。
    ("qwen/qwen2.5-7b", "H100_GPU", "bf16", 8, 1, 2048, 256),
    ("meta-llama/llama-3.2-1b", "TPUv5e", "bf16", 1, 1, 2048, 256),
    ("meta-llama/llama-3.2-1b", "TPUv5e", "bf16", 4, 1, 4096, 512),
    ("meta-llama/llama-3.2-3b", "H100_GPU", "bf16", 1, 1, 2048, 256),
]

# Rust 侧精度名 → GenZ 侧精度名(GenZ/npu.py 的 multiplier 表用的就是这套名字)
RUST_BITS_TO_GENZ = {
    "bf16": "bf16",
    "fp8": "fp8",
    "int8": "int8",
    "int4": "int4",
    "fp4": "fp4",
    "int2": "int2",
    "fp32": "f32",  # GenZ 叫 f32
}

def collect(python: str):
    """在给定解释器(装好 GenZ 的 venv)里跑采集脚本,返回 cases 列表。"""
    script = (
        "import json, sys\n"
        "from GenZ import prefill_modeling, decode_modeling\n"
        "matrix = json.loads(sys.argv[1])\n"
        "bits_map = json.loads(sys.argv[2])\n"
        "out = []\n"
        "for model, system, bits, tp, batch, inp, outp in matrix:\n"
        "    kw = dict(model=model, batch_size=batch,\n"
        "        input_tokens=inp, system_name=system, system_eff=1,\n"
        "        bits=bits_map[bits], tensor_parallel=tp)\n"
        "    ttft = prefill_modeling(**kw)['Latency']\n"
        "    dec = decode_modeling(output_tokens=outp, Bb=1, **kw)\n"
        "    tpot = dec['Latency']\n"
        "    # model_profiling=True 时返回 (op_df, summary_table) 元组\n"
        "    summ = decode_modeling(output_tokens=outp, Bb=1,\n"
        "        model_profiling=True, **kw)[1].iloc[0]\n"
        "    out.append({'model': model, 'system': system, 'bits': bits,\n"
        "        'tp': tp, 'batch': batch, 'input': inp, 'output': outp,\n"
        "        'ttft_ms': float(ttft), 'tpot_ms': float(tpot),\n"
        "        'weights_mb': float(summ['Total Weights (MB)']),\n"
        "        'kv_mb': float(summ['KV Cache (MB)'])})\n"
        "print(json.dumps(out))\n"
    )
    try:
        res = subprocess.run(
            [python, "-c", script, json.dumps(MATRIX), json.dumps(RUST_BITS_TO_GENZ)],
            capture_output=True, text=True,
        )
    except OSError as e:
        # GENZ_PYTHON 指向的解释器不存在 / 不可执行
        raise SystemExit(
            f"无法启动解释器 {python!r}:{e}\n"
            "请确认 GENZ_PYTHON 指向装好 GenZ 的 venv 里的 python。"
        )
    if res.returncode != 0:
        # 不用 check=True:它抛的 CalledProcessError 不带 stderr,排错时看不到 GenZ 到底报了什么。
        # 采集失败时不落盘任何 fixture(写入发生在 main() 的 collect 之后)。
        raise SystemExit(
            f"GenZ 采集失败(exit {res.returncode},python = {python})\n"
            f"--- stderr(末 4000 字符)---\n{res.stderr[-4000:]}"
        )
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError as e:
        raise SystemExit(
            f"GenZ 的输出不是合法 JSON({e})。stdout 末 2000 字符:\n{res.stdout[-2000:]}"
        )


RUST_MODEL = {
    "meta-llama/llama-3.1-8b": "meta-llama/Llama-3.1-8B",
    "meta-llama/llama-3.1-70b": "meta-llama/Llama-3.1-70B",
    "meta-llama/llama-3.2-1b": "meta-llama/Llama-3.2-1B",
    "meta-llama/llama-3.2-3b": "meta-llama/Llama-3.2-3B",
    "mistralai/mistral-7b": "mistralai/Mistral-7B",
    "qwen/qwen2.5-7b": "Qwen/Qwen2.5-7B",
}
RUST_SYSTEM = {
    "A100_80GB_GPU": "A100_80GB_GPU",
    "H100_GPU": "H100_GPU",
    "GH200_GPU": "GH200_GPU",
    "MI300X": "MI300X",
    "TPUv5e": "TPUv5e",
}


def emit_rust(cases) -> str:
    """渲染 parity_data.rs 的全文(不落盘;名字映射缺失时 SystemExit)。"""
    lines = [
        "// 本文件由 tools/gen_parity.py 自动生成,请勿手改。",
        "// 口径:ttft_ms/tpot_ms 为 GenZ(system_eff=1, decode Bb=1)的 Latency;",
        "// weights_mb/kv_mb 为 GenZ summary_table 的 MB(2^20 字节,TP 分片后每卡)。",
        "pub struct ParityCase {",
        "    pub model: &'static str,",
        "    pub system: &'static str,",
        "    pub bits: &'static str,",
        "    pub tp: u32,",
        "    pub batch: u64,",
        "    pub input: u64,",
        "    pub output: u64,",
        "    pub ttft_ms: f64,",
        "    pub tpot_ms: f64,",
        "    pub weights_mb: f64,",
        "    pub kv_mb: f64,",
        "}",
        "",
        "pub const CASES: &[ParityCase] = &[",
    ]
    def rq(s: str) -> str:  # Rust 字符串字面量
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

    for c in cases:
        model = RUST_MODEL.get(c["model"])
        system = RUST_SYSTEM.get(c["system"])
        if model is None or system is None:
            # 裸 KeyError 只会打印一个键名,看不出该去哪张表补
            raise SystemExit(
                f"矩阵项没有登记 Rust 侧的名字映射: {c['model']!r} / {c['system']!r}\n"
                "请补 RUST_MODEL / RUST_SYSTEM(两边的名字大小写并不总是一致)。"
            )
        lines.append(
            f"    ParityCase {{ model: {rq(model)}, system: {rq(system)}, "
            f"bits: {rq(c['bits'])}, tp: {c['tp']}, batch: {c['batch']}, "
            f"input: {c['input']}, output: {c['output']}, "
            f"ttft_ms: {c['ttft_ms']!r}, tpot_ms: {c['tpot_ms']!r}, "
            f"weights_mb: {c['weights_mb']!r}, kv_mb: {c['kv_mb']!r} }},"
        )
    lines += ["];", ""]
    return "\n".join(lines)


def write_fixtures(cases):
    """把采集结果落盘:parity.json(审计用)+ parity_data.rs(测试 include!)。

    两份内容都先在内存里生成完再一起写:render_rust 会在名字映射缺失时 SystemExit,
    若先写了 parity.json 再渲染,失败时就留下「json 新、.rs 旧」的半成品
    (collect 的约定是「采集失败不落盘任何 fixture」,这里同样适用)。
    """
    rust = emit_rust(cases)
    js = json.dumps({"cases": cases}, indent=2) + "\n"
    FIXDIR.mkdir(parents=True, exist_ok=True)
    (FIXDIR / "parity.json").write_text(js, encoding="utf-8")
    (FIXDIR / "parity_data.rs").write_text(rust, encoding="utf-8")
    print(f"wrote {len(cases)} cases -> {FIXDIR}/parity.json, parity_data.rs")


def main():
    python = os.environ.get("GENZ_PYTHON", sys.executable)
    cases = collect(python)
    write_fixtures(cases)
    print_summary(cases)


def print_summary(cases):
    """打印 README 可直接粘贴的摘要(案例数 + 各精度档覆盖)。"""
    by_bits = {}
    for c in cases:
        by_bits[c["bits"]] = by_bits.get(c["bits"], 0) + 1
    print()
    print("--- README 摘要 ---")
    print(f"案例数: {len(cases)}")
    print("精度覆盖: " + ", ".join(f"{k}×{v}" for k, v in sorted(by_bits.items())))
    print("两份 README 里的案例数、精度覆盖段落与 parity 输出块都要同步 —— "
          "推荐直接跑 tools/refresh_parity.py,它会自动改写;手动改的话,"
          "parity 输出块换成下面命令的实测值:")
    print()
    print("    cargo test -p analyzer --test parity -- --nocapture")
    print()


if __name__ == "__main__":
    main()
