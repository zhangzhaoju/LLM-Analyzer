#!/usr/bin/env python3
"""一条命令跑完「重新生成 parity fixture → 跑 parity → 同步 README 数字 → 全量验证」。

背景:parity fixture 由真实 GenZ 生成,隔一段时间就要重新生成一次;而 README 里
引用了案例数与实测误差 —— 手工同步迟早会忘,文档数字就会悄悄过期(本项目就出现过
「每个模型的 KV/token 都少一半」那类文档漂移)。

用法:
  python3 tools/refresh_parity.py                    # 生成 + 跑 parity + 改 README + 全量验证
  python3 tools/refresh_parity.py --no-readme        # 只生成 + 跑 parity
  python3 tools/refresh_parity.py --dry-run          # 只采集并预览 README 的 diff,什么都不落盘
  GENZ_PYTHON=/tmp/genz_venv/bin/python python3 tools/refresh_parity.py

前置条件:装好 GenZ 的 Python 环境(GENZ_PYTHON 指向它,或当前解释器已能 import GenZ)。
"""

import argparse
import difflib
import os
import unicodedata
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

import gen_parity  # noqa: E402

READMES = ["README.md", "README.zh-CN.md"]

# parity 测试自己打印的那一行,两份 README 都原样引用了它
PARITY_LINE = re.compile(
    r"parity: \d+ cases, max rel err ttft=[\d.]+ tpot=[\d.]+ weights=[\d.]+ kv=[\d.]+"
)

# 「fixture 覆盖了哪些精度」那一段:整段重写,而不是零散替换数字 ——
# 重新生成之后 bf16/fp8-only 这类描述会失效,零散替换会留下自相矛盾的句子。
#
# 段落以「下一个空行」为界:只重写这一段,不会把同节后面的其它段落一起吞掉;
# 重写之后段落后面仍是空行,工具可以反复运行(idempotent)。
COVERAGE_EN = re.compile(r"The generator's matrix covers .*?(?=\n\n)", re.DOTALL)
COVERAGE_ZH = re.compile(r"生成器的矩阵覆盖 .*?(?=\n\n)", re.DOTALL)
# 案例数:英文 "**N golden cases**" / 中文 "**N 组**"
CASE_COUNT_EN = re.compile(r"\*\*\d+ golden cases\*\*")
CASE_COUNT_ZH = re.compile(r"\*\*\d+ 组\*\*")


def run(cmd):
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)


def collect():
    python = os.environ.get("GENZ_PYTHON", sys.executable)
    print(f"== 1/4 用 GenZ 采集金标准(python = {python})==", flush=True)
    cases = gen_parity.collect(python)
    print(f"   采集到 {len(cases)} 组", flush=True)
    return cases


def sub_once_in(text, pattern, repl, what, name):
    """恰好替换一次;零次命中说明 README 的写法变了,静默跳过会让文档悄悄过期。"""
    text, cnt = pattern.subn(repl, text)
    if cnt != 1:
        raise SystemExit(
            f"{name}: 「{what}」应恰好出现一次,实际匹配到 {cnt} 处 —— "
            "请手工核对,别让正则乱改"
        )
    return text


def run_parity():
    print("== 2/4 跑 parity 测试 ==", flush=True)
    r = run(["cargo", "test", "-p", "analyzer", "--test", "parity", "--", "--nocapture"])
    out = r.stdout + r.stderr
    line = None
    for ln in out.splitlines():
        if ln.startswith("parity:"):
            line = ln.strip()
    if r.returncode != 0:
        print(out[-4000:])
        raise SystemExit("parity 测试未通过 —— 先修模型再改文档")
    if line is None:
        print(out[-2000:])
        raise SystemExit("没抓到 parity 输出行")
    print(f"   {line}", flush=True)
    return line


SUB_BYTE = ("int4", "fp4", "int2")
# 行首不允许出现的收尾标点(宁可当前行略宽,也不让它开头)
NO_LINE_START = "、,。)〕」』—;:%"


def display_width(s):
    """终端/编辑器里的显示宽度:CJK 全角字符算两列。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def wrap_display(text, width=80):
    """按显示宽度折行:ASCII 词与 `code` 不拆开,行首不留收尾标点。
    两份 README 的正文都是手工按约 80 列折的,生成的段落要与之同风格。"""
    tokens = re.findall(r"`[^`]*`|[A-Za-z0-9_][A-Za-z0-9_×./:%-]*|\s+|.", text)
    lines, cur, cur_w = [], "", 0
    for tok in tokens:
        w = display_width(tok)
        if (
            cur
            and cur_w + w > width
            and not tok.isspace()
            and tok not in NO_LINE_START
        ):
            lines.append(cur.rstrip())
            cur, cur_w = "", 0
            if tok.isspace():
                continue
        cur += tok
        cur_w += w
    if cur:
        lines.append(cur.rstrip())
    return "\n".join(lines)


def coverage_paragraph(cases):
    """按实际数据生成「fixture 覆盖」段落(中英各一份)。"""
    by_bits = {}
    for c in cases:
        by_bits[c["bits"]] = by_bits.get(c["bits"], 0) + 1
    order = ["bf16", "fp8", "int8", "int4", "fp32", "fp4", "int2"]
    seen = [b for b in order if b in by_bits] + [
        b for b in sorted(by_bits) if b not in order
    ]
    n = len(cases)
    has_sub_byte = any(b in by_bits for b in SUB_BYTE)

    en_list = ", ".join(f"`{b}`" for b in seen[:-1]) + f" and `{seen[-1]}`"
    zh_list = "、".join(f"`{b}`" for b in seen)
    en = (
        f"The generator's matrix covers {en_list}. The checked-in fixture set holds "
        f"all {n} of those cases ({', '.join(f'{b}×{by_bits[b]}' for b in seen)})"
        + (
            f", so the sub-byte rows are checked by the automated suite as well, "
            f"on top of the dedicated `int4` golden above."
            if has_sub_byte
            else "."
        )
        + " Re-run `tools/refresh_parity.py` to regenerate the fixtures and re-sync "
        "the numbers quoted in this section."
    )
    zh = (
        f"生成器的矩阵覆盖 {zh_list}。仓库里签入的 fixture 就是这 {n} 组"
        f"({'、'.join(f'{b}×{by_bits[b]}' for b in seen)})"
        + (
            f"—— sub-byte 档位也进了自动化用例,和上面那条专门的 int4 金标准互为补充。"
            if has_sub_byte
            else "。"
        )
        + "重跑 `tools/refresh_parity.py` 即可重新生成 fixture 并同步本节引用的数字。"
    )
    return wrap_display(en), wrap_display(zh)


def patch_readmes(cases, parity_line, dry_run=False):
    print("== 3/4 同步两份 README 的数字 ==", flush=True)
    n = len(cases)
    cov_en, cov_zh = coverage_paragraph(cases)
    for name in READMES:
        path = REPO / name
        text = path.read_text(encoding="utf-8")
        orig = text

        # parity 输出行(两份 README 都原样引用);dry-run 时还没有新的实测值,保留原行
        if parity_line is not None:
            text = sub_once_in(text, PARITY_LINE, parity_line, "parity 输出行", name)

        # 案例数
        if name == "README.md":
            text = sub_once_in(text, CASE_COUNT_EN, f"**{n} golden cases**", "案例数", name)
        else:
            text = sub_once_in(text, CASE_COUNT_ZH, f"**{n} 组**", "案例数", name)

        # 覆盖段落整段重写
        if name == "README.md":
            text = sub_once_in(text, COVERAGE_EN, lambda _m: cov_en, "fixture 覆盖段落", name)
        else:
            text = sub_once_in(text, COVERAGE_ZH, lambda _m: cov_zh, "fixture 覆盖段落", name)

        if text != orig:
            if dry_run:
                print(f"   {name}: 将改动 ↓", flush=True)
                print(
                    "\n".join(
                        difflib.unified_diff(
                            orig.splitlines(), text.splitlines(), name, name + "(新)",
                            n=1,
                        )
                    ),
                    flush=True,
                )
            else:
                path.write_text(text, encoding="utf-8")
                print(f"   {name}: 已更新", flush=True)
        else:
            print(f"   {name}: 无变化", flush=True)
    if dry_run:
        print("   (dry-run,未落盘;parity 输出行要实跑测试后才能更新)", flush=True)


def verify():
    print("== 4/4 全量验证 ==", flush=True)
    ok = True
    for cmd, label in [
        (["cargo", "fmt", "--all", "--check"], "fmt"),
        (["cargo", "clippy", "--workspace", "--all-targets", "--", "-D warnings"], "clippy"),
        (["cargo", "test", "--workspace"], "test"),
    ]:
        r = run(cmd)
        status = "OK" if r.returncode == 0 else "FAIL"
        print(f"   {label}: {status}", flush=True)
        if r.returncode != 0:
            ok = False
            print((r.stdout + r.stderr)[-3000:])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-readme", action="store_true", help="不修改 README")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要改什么")
    ap.add_argument("--no-verify", action="store_true", help="跳过全量验证")
    args = ap.parse_args()

    cases = collect()
    if args.dry_run:
        # 只预览:不落盘 fixture(否则仓库会停在「fixture 是新值、README 还是旧值」
        # 的不一致状态,而 readme_catalog 测试照样绿),也就无从跑 parity。
        if not args.no_readme:
            print("== 预览 README 的改动 ==", flush=True)
            patch_readmes(cases, None, dry_run=True)
        print("\n完成(dry-run)。", flush=True)
        return

    gen_parity.write_fixtures(cases)
    parity_line = run_parity()
    if not args.no_readme:
        patch_readmes(cases, parity_line)
    if not args.no_verify:
        if not verify():
            raise SystemExit("全量验证未通过")
    print("\n完成。", flush=True)


if __name__ == "__main__":
    main()
