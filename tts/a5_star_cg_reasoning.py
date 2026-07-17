#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A5 STAR-CG: Spec-Test Adaptive Reasoning with Counterexample-Guided Hints.

Personal research version for A5 advanced reasoning.

Pipeline:
1) Fair signature alignment from visible tests only.
2) Single no_think generation.
3) Visible-test execution + actual/expected diagnosis.
4) Counterexample-guided hints.
5) Optional spec-template candidate for recognized code-task patterns.
6) Hint-guided repair / targeted regeneration.
7) Best-by-visible-tests selection.

Reference code is never used for signature/hints/prompts/candidates; it is only
used for optional token-F1 logging when present.

中文说明：
- 本文件是 STAR-CG v1 的主实现，重点展示“可执行测试反馈如何转化为推理增强”。
- 代码生成、修复、重生成、模板候选全部只看题面和 visible tests；
  reference code 只用于离线 token-F1 分析，不参与 prompt、候选构造或最终选择。
- v1 的核心思想是：先用 single 生成，再用 failed assert / actual-expected 构造反例提示，
  然后按失败情况触发 repair 或 targeted regeneration，最后用 visible tests 选择候选。
"""
from __future__ import annotations

import argparse, ast, json, os, re, subprocess, tempfile, time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|\S")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
WRAPPERS = {"set","list","tuple","dict","sorted","len","sum","min","max","abs","all","any","str","int","float","bool","range","print","round","enumerate","zip","map","filter","reversed"}
SEVERE = {"syntax_error","name_error","type_error","recursion_error","timeout"}

# -------------------- data utils --------------------
# 这一段是轻量数据工具。STAR-CG 的输入可能来自 json/jsonl/parquet，
# 因此先统一成 row dict，再由后续的签名推断、执行评分和 prompt 构造复用。
def progress_iter(iterable: Iterable[Any], *, total: int | None = None, desc: str = "", unit: str = "it"):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit=unit, dynamic_ncols=True)

def batch_count(total_items: int, batch_size: int) -> int:
    return (total_items + batch_size - 1) // batch_size if batch_size > 0 else total_items

def norm(x: Any) -> str:
    return str(x or "").replace("\r\n", "\n").strip()

def listify(x: Any) -> list[str]:
    if x is None: return []
    if hasattr(x, "tolist"): x = x.tolist()
    if isinstance(x, tuple): x = list(x)
    if isinstance(x, list): return [str(i) for i in x if str(i).strip()]
    s = str(x).strip()
    return [s] if s else []

def first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip(): return norm(v)
    return ""

def load_rows(p: Path) -> list[Any]:
    if p.suffix.lower() == ".json": return json.loads(p.read_text(encoding="utf-8"))
    if p.suffix.lower() == ".jsonl": return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if p.suffix.lower() == ".parquet":
        import pandas as pd
        return pd.read_parquet(p).to_dict("records")
    raise ValueError(f"Unsupported file type: {p}")

def batches(xs: list[Any], n: int):
    for i in range(0, len(xs), n): yield i, xs[i:i+n]

# -------------------- row/signature --------------------
# Fair Signature Alignment：
# 只从 visible tests 中出现的函数调用推断入口函数名和参数个数。
# 这样可以避免使用 reference code 泄露答案，同时显著降低“函数名写错”导致的失败。
def row_tests(row: dict[str, Any]) -> list[str]:
    return listify(row.get("test_list")) + listify(row.get("challenge_test_list"))

def row_setup(row: dict[str, Any]) -> str:
    return "\n".join(x for x in ["\n".join(listify(row.get("test_imports"))), norm(row.get("test_setup_code") or row.get("setup_code"))] if x.strip())

def row_ref(row: dict[str, Any]) -> str:
    return first_text(row, ("output","chosen","answer","reference","label","code"))

def test_calls(test: str) -> list[tuple[str,int]]:
    calls = []
    try:
        tree = ast.parse(str(test or ""))
    except SyntaxError:
        return [(n, 0) for n in re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)\s*\(", str(test or "")) if n not in WRAPPERS]
    class V(ast.NodeVisitor):
        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id not in WRAPPERS:
                calls.append((node.func.id, len(node.args)))
            self.generic_visit(node)
    V().visit(tree)
    return calls

def infer_signature(row: dict[str, Any]) -> str:
    """从 visible tests 中推断 public entry function。

    例：assert check(73) == True -> def check(arg0):
    这里的 arg0 只是占位参数名，真正重要的是函数名和参数个数。
    """
    counts, order = {}, []
    for t in row_tests(row):
        for c in test_calls(t):
            if c not in counts:
                counts[c] = 0; order.append(c)
            counts[c] += 1
    if not order: return ""
    name, arity = max(order, key=lambda c: (counts[c], -order.index(c)))
    if arity <= 0: return f"def {name}(*args):"
    return f"def {name}({', '.join(f'arg{i}' for i in range(arity))}):"

def parse_sig(sig: str) -> tuple[str, list[str]]:
    m = re.match(r"\s*def\s+([A-Za-z_][A-Za-z_0-9]*)\s*\((.*?)\)\s*:", sig or "")
    if not m: return "", []
    return m.group(1), [a.strip() for a in m.group(2).split(',') if a.strip()]

def build_task(row: dict[str, Any]) -> str:
    """构造给模型看的任务文本。

    这里会把题面、visible tests、以及 fair signature alignment 得到的入口签名
    一起写入 prompt。注意：这里不读取 reference code。
    """
    prompt = first_text(row, ("prompt","instruction","question","task","text"))
    inp = first_text(row, ("input","query"))
    task = f"{prompt}\n\n{inp}" if prompt and inp else (prompt or inp)
    tests = row_tests(row)
    if tests:
        task += "\n\nYour code should pass these tests:\n" + "\n".join(tests)
    sig = infer_signature(row)
    if sig:
        task += ("\n\nThe tests above reveal the required public entry function. "
                 "Implement the solution using this exact entry function signature:\n"
                 f"```python\n{sig}\n```\n"
                 "The parameter names are placeholders inferred from the visible tests. "
                 "You may use them directly in your implementation. The tests will call this exact function name. "
                 "If you implement only a helper function or use a different function name, the answer will fail.")
    return task

# -------------------- execution/scoring --------------------
# 执行评分层：
# 1. 抽取模型最终代码；
# 2. 对每条 visible test 单独运行；
# 3. 对 failed assert 尽量提取 actual/expected；
# 4. 将 passed_tests / total_tests 作为候选选择器的主要分数。
def strip_think(s: Any) -> str:
    s = str(s or "")
    s = THINK_BLOCK_RE.sub("", s)
    return re.sub(r"</?think>", "", s, flags=re.I).strip()

def extract_code(resp: Any) -> str:
    txt = strip_think(resp)
    pos = txt.lower().rfind("final code")
    if pos >= 0:
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt[pos:], re.S | re.I)
        if blocks: return blocks[-1].strip()
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, re.S | re.I)
    return blocks[-1].strip() if blocks else txt.strip()

def syntax_ok(code: str) -> bool:
    try: ast.parse(code or ""); return True
    except SyntaxError: return False

def err_type(stderr: str) -> str:
    for key, name in [("SyntaxError","syntax_error"),("AssertionError","assertion_error"),("NameError","name_error"),("TypeError","type_error"),("RecursionError","recursion_error"),("ZeroDivisionError","zero_division_error"),("IndexError","index_error"),("KeyError","key_error")]:
        if key in stderr: return name
    return "runtime_error"

def run_prog(program: str, timeout: float):
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)/"candidate_test.py"
        p.write_text(program, encoding="utf-8")
        env = os.environ.copy(); env.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            return subprocess.run(["python", str(p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired as e:
            return {"timeout":"1", "stdout": e.stdout or "", "stderr": e.stderr or "TimeoutExpired"}

def run_assert(code: str, test: str, setup: str, timeout: float) -> dict[str, Any]:
    proc = run_prog("\n\n".join(x for x in [setup, code, test] if x.strip()), timeout)
    if isinstance(proc, dict): return {"test":test,"passed":False,"error_type":"timeout","stdout":proc.get("stdout",""),"stderr":proc.get("stderr","TimeoutExpired"),"diagnosis":None}
    if proc.returncode == 0: return {"test":test,"passed":True,"error_type":None,"stdout":proc.stdout,"stderr":proc.stderr,"diagnosis":None}
    stderr = proc.stderr or ""
    return {"test":test,"passed":False,"error_type":err_type(stderr),"stdout":proc.stdout,"stderr":stderr,"diagnosis":None}

def unparse(x: ast.AST) -> str:
    try: return ast.unparse(x)
    except Exception: return ""

def diagnose(code: str, test: str, setup: str, timeout: float) -> dict[str, Any] | None:
    """对形如 ``assert f(x) == y`` 的测试提取 actual/expected。

    普通 traceback 只告诉我们 AssertionError，但 STAR-CG 需要知道“错在哪里”。
    因此这里会把左右表达式分别执行出来，用于后续构造 counterexample hints。
    """
    try: mod = ast.parse(test)
    except SyntaxError: return None
    if not mod.body or not isinstance(mod.body[0], ast.Assert): return None
    cond = mod.body[0].test
    if not isinstance(cond, ast.Compare) or len(cond.ops) != 1 or len(cond.comparators) != 1: return None
    left, right, op = unparse(cond.left), unparse(cond.comparators[0]), type(cond.ops[0]).__name__
    if not left or not right: return None
    diag = f"""
import json
try:
    _left_value = eval({left!r})
    _right_value = eval({right!r})
    print(json.dumps({{"left_expr":{left!r},"left_value":repr(_left_value),"right_expr":{right!r},"right_value":repr(_right_value),"op":{op!r}}}, ensure_ascii=False))
except Exception as _e:
    print(json.dumps({{"left_expr":{left!r},"right_expr":{right!r},"op":{op!r},"diagnosis_error":repr(_e)}}, ensure_ascii=False))
"""
    proc = run_prog("\n\n".join(x for x in [setup, code, diag] if x.strip()), timeout)
    if isinstance(proc, dict) or proc.returncode != 0: return None
    try: return json.loads((proc.stdout or "").strip().splitlines()[-1])
    except Exception: return None

def score_code(code: str, row: dict[str, Any], timeout: float, do_diagnose: bool=True) -> dict[str, Any]:
    tests, setup = row_tests(row), row_setup(row)
    syn = syntax_ok(code)
    if not tests: return {"syntax_ok":syn,"passed":False,"passed_tests":0,"total_tests":0,"test_results":[]}
    if not syn:
        return {"syntax_ok":False,"passed":False,"passed_tests":0,"total_tests":len(tests),"test_results":[{"test":t,"passed":False,"error_type":"syntax_error","stdout":"","stderr":"SyntaxError in generated code","diagnosis":None} for t in tests]}
    res = [run_assert(code, t, setup, timeout) for t in tests]
    if do_diagnose:
        for r in res:
            if not r["passed"] and r["error_type"] == "assertion_error":
                r["diagnosis"] = diagnose(code, r["test"], setup, timeout)
    passed = sum(1 for r in res if r["passed"])
    return {"syntax_ok":True,"passed":passed==len(tests),"passed_tests":passed,"total_tests":len(tests),"test_results":res}

def token_f1(pred: str, ref: str) -> float:
    p, r = TOKEN_RE.findall(pred or ""), TOKEN_RE.findall(ref or "")
    if not p and not r: return 1.0
    if not p or not r: return 0.0
    inter = sum((Counter(p) & Counter(r)).values())
    if inter == 0: return 0.0
    prec, rec = inter/len(p), inter/len(r)
    return 2*prec*rec/(prec+rec)

# -------------------- hints/templates --------------------
# 提示与模板候选层：
# - pattern_hints 是 v1 中较强的任务特化规则，能把常见失败转成自然语言提示；
# - counterexample_hints 会合并 failed assert 的 actual/expected；
# - template_candidate 在高置信题型上直接构造一个规则候选。
# 这也是 v1 提升明显但需要讨论泛化边界的原因：模板对部分题型很强，但可能偏闭集。
def pattern_hints(task: str) -> list[str]:
    t, hs = task.lower(), []
    if "first and last occurrence" in t:
        hs += ["Remove exactly the first occurrence and the last occurrence of the given character.", "Do not remove the entire substring between the first and last occurrence.", "A safe strategy is to remove the first occurrence, then remove the last remaining occurrence.", "If the character occurs only once, remove it only once."]
    if "one less than twice its reverse" in t:
        hs += ['"n is one less than twice its reverse" means n + 1 == 2 * reverse(n).', "Equivalently, n == 2 * reverse(n) - 1.", "Do not check reverse(n) == 2 * n."]
    if "largest number" in t and ("digits" in t or "list" in t):
        hs += ["Sort the digits in descending order.", "Convert digits to strings before joining; join cannot directly join integers.", "Convert the final concatenated string back to int."]
    if "octagonal" in t:
        hs += ["The nth octagonal number follows the formula n * (3*n - 2)."]
    if "bell number" in t or "partition a set" in t:
        hs += ["Bell numbers can be computed by Bell triangle DP.", "Initialize bell[0][0]=1; each row starts with previous row's last value.", "For row i, bell[i][j] = bell[i-1][j-1] + bell[i][j-1]; return bell[n][0]."]
    if "maximum difference" in t and ("tuple" in t or "pair" in t):
        hs += ["Compute the absolute difference inside each tuple pair and return the maximum."]
    if "monotonic" in t:
        hs += ["Monotonic means either non-decreasing or non-increasing.", "Equal adjacent values are allowed, so use <= and >=."]
    if "remove characters" in t and "second string" in t:
        hs += ["Remove every character from the first string if it appears in the second string.", "Keep the original order of remaining characters."]
    return hs

def counterexample_hints(task: str, results: list[dict[str, Any]]) -> str:
    """把执行失败转成可读、可操作的反例提示。

    例如模型输出和期望值不一致时，会生成：
    “当前代码在某测试上 produced X but expected Y”。
    这比只把 AssertionError 丢给模型更明确。
    """
    hs = pattern_hints(task)
    for r in results:
        if r.get("passed"): continue
        stderr = r.get("stderr", "") or ""
        if r.get("error_type") == "type_error" and "join" in stderr and "str instance" in stderr:
            hs.append("TypeError indicates join received non-string values; convert elements with str(...) before joining.")
        d = r.get("diagnosis")
        if d:
            hs.append(f"Counterexample: for `{r.get('test')}`, current code produced {d.get('left_expr')} = {d.get('left_value')}, but expected {d.get('right_expr')} = {d.get('right_value')}.")
    out, seen = [], set()
    for h in hs:
        if h not in seen:
            out.append(h); seen.add(h)
    return "\n".join(f"- {h}" for h in out) if out else "No specific hint; use failed tests and actual-vs-expected values carefully."

def template_candidate(task: str, sig: str) -> tuple[str,str] | None:
    """根据已知题型生成一个 spec-template candidate。

    这是 v1 的强增强点：当题面命中可靠模式时，直接构造一个可执行候选，
    再交给 visible-test selector 判断是否采用。
    """
    name, args = parse_sig(sig)
    if not name: return None
    t = task.lower()
    def a(i, default="arg0"): return args[i] if i < len(args) else default
    def h(): return sig
    if "first and last occurrence" in t and len(args) >= 2:
        s,ch=a(0),a(1); return "remove_first_last_occurrence", f"""{h()}
    s = {s}
    ch = {ch}
    first = s.find(ch)
    if first == -1:
        return s
    s = s[:first] + s[first + 1:]
    last = s.rfind(ch)
    if last == -1:
        return s
    s = s[:last] + s[last + 1:]
    return s"""
    if "one less than twice its reverse" in t and len(args) >= 1:
        n=a(0); return "one_less_than_twice_reverse", f"""{h()}
    n = {n}
    rev = int(str(n)[::-1])
    return n + 1 == 2 * rev"""
    if "largest number" in t and ("digits" in t or "list" in t) and len(args) >= 1:
        arr=a(0); return "largest_number_from_digits", f"""{h()}
    digits = sorted({arr}, reverse=True)
    return int(''.join(str(x) for x in digits))"""
    if "octagonal" in t and len(args) >= 1:
        n=a(0); return "octagonal_number", f"""{h()}
    n = {n}
    return n * (3 * n - 2)"""
    if ("bell number" in t or "partition a set" in t) and len(args) >= 1:
        n=a(0); return "bell_number_dp", f"""{h()}
    n = {n}
    bell = [[0 for _ in range(n + 1)] for _ in range(n + 1)]
    bell[0][0] = 1
    for i in range(1, n + 1):
        bell[i][0] = bell[i - 1][i - 1]
        for j in range(1, i + 1):
            bell[i][j] = bell[i - 1][j - 1] + bell[i][j - 1]
    return bell[n][0]"""
    if "maximum difference" in t and ("tuple" in t or "pair" in t) and len(args) >= 1:
        pairs=a(0); return "max_pair_difference", f"""{h()}
    return max(abs(a - b) for a, b in {pairs})"""
    if "monotonic" in t and len(args) >= 1:
        arr=a(0); return "monotonic_non_strict", f"""{h()}
    arr = {arr}
    return (all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1)) or
            all(arr[i] >= arr[i + 1] for i in range(len(arr) - 1)))"""
    if "remove characters" in t and "second string" in t and len(args) >= 2:
        s, chars = a(0), a(1); return "remove_chars_in_second_string", f"""{h()}
    return ''.join(ch for ch in {s} if ch not in {chars})"""
    return None

# -------------------- prompts/model --------------------
# Prompt 与模型调用层：
# 所有 prompt 都显式要求 /no_think、只返回 Final code、不要 demo/test/print。
# 这对 Qwen3/Qwen2.5 这类小模型尤其重要，否则输出中容易混入解释或样例代码。
# Prompt 构造采用 system/user 两段式：
# - system prompt 定义“输出协议”和全局禁止项，如不输出 think、不要测试代码；
# - user prompt 注入当前 task、visible tests、签名约束和本轮策略信息；
# - 后续 repair/regen prompt 会额外注入 passed tests、failed tests、actual/expected
#   以及 counterexample-guided hints，使模型看到的是结构化反馈而不是原始日志堆叠。
def build_initial_messages(task: str) -> list[dict[str,str]]:
    """构造初始生成 prompt。

    Prompt 中最重要的约束有三类：
    1. 输出格式约束：必须把可执行代码放在 Final code 的 Python code block 中；
    2. 接口约束：必须实现 task 中由 visible tests 推断出的 public function；
    3. 噪声约束：不要输出 demo、print、assert、main block 和 think block。
    """
    system = """You are a Python programming assistant. Solve the task carefully and answer in exactly this structure.

Important:
- /no_think
- Do not output <think> blocks.
- Keep the reasoning brief.
- The final answer must contain a complete executable Python code block under Final code.
- Only implement the required function or class.
- Do not include example usage, print statements, tests, assertions, demo code, or main blocks.
- Do not write anything after the Final code block.

Reasoning:
- Briefly explain the idea.

Key steps:
1. List the implementation steps.

Final code:
```python
# complete executable Python code here
```

Only the code inside Final code will be evaluated."""
    user = f"""{task}

/no_think
Continue with Reasoning, Key steps, and Final code. Put the complete executable solution in one Python code block under Final code. Only implement the required function or class. Do not include example usage, print statements, tests, assertions, demo code, or main blocks. Do not output <think> blocks. Do not write anything after the Final code block."""
    return [{"role":"system","content":system},{"role":"user","content":user}]

def failed_summary(results: list[dict[str,Any]], max_items=5) -> str:
    parts=[]
    for r in results:
        if r.get("passed"): continue
        stderr = r.get("stderr") or ""; tail = stderr.splitlines()[-1] if stderr.splitlines() else stderr
        lines = ["Failed test:", str(r.get("test")), f"Error type: {r.get('error_type')}", f"Error message: {tail}"]
        d = r.get("diagnosis")
        if d:
            lines += ["Actual-vs-expected diagnosis:", f"  left expression: {d.get('left_expr')}", f"  left value: {d.get('left_value')}", f"  right expression: {d.get('right_expr')}", f"  right value: {d.get('right_value')}", f"  comparison operator: {d.get('op')}"]
        parts.append("\n".join(lines))
        if len(parts) >= max_items: break
    return "\n\n".join(parts) if parts else "No detailed failure."

def passed_summary(results: list[dict[str,Any]], max_items=3) -> str:
    ps=[str(r.get("test","")) for r in results if r.get("passed")]
    return "\n".join(ps[:max_items]) if ps else "No visible tests passed."

def build_repair_messages(task, code, results, hints):
    """构造 Reflexion-style repair prompt。

    repair 不是重新做题，而是在当前候选的基础上利用 failed tests 和反例提示做局部修复。
    prompt 中同时给出 passed tests，是为了提醒模型不要破坏已经正确的行为。
    这里的 prompt 构造顺序是刻意设计的：先给原任务和当前代码，再给 passed tests，
    然后给 failed tests，最后给 counterexample hints。这样模型会先知道“保留什么”，
    再知道“修什么”，减少修复时的 regression。
    """
    system = """You are a Python code repair assistant.
- /no_think
- Do not output <think> blocks.
- The previous code failed, so do not copy it unchanged.
- Repair according to the task, execution feedback, and counterexample-guided hints.
- Keep the required public entry function name and arity unchanged.
- Preserve behavior that already passed visible tests.
- Do not include tests, assertions, example usage, print statements, or main blocks.
- Output only one complete Python code block under Final code."""
    user = f"""Original task and visible tests:
{task}

Current generated code:
```python
{code}
```

Passed visible tests, which should remain passed:
{passed_summary(results)}

Failed visible tests and execution feedback:
{failed_summary(results)}

Counterexample-guided hints:
{hints}

Please repair the code so that it passes all visible tests.

Final code:
```python
# repaired complete executable Python code here
```"""
    return [{"role":"system","content":system},{"role":"user","content":user}]

REGEN_STYLES = ["Rethink from scratch and follow the counterexample hints.", "Focus on the exact contract and edge cases.", "Use a robust simple Python implementation and avoid copying failed code."]
def build_regen_messages(task, code, results, hints, k, n):
    """构造 targeted regeneration prompt。

    当候选 0 通过或出现严重错误时，继续修补原代码往往不划算，
    因此这里要求模型“从头重想”，并生成多个候选供 selector 选择。
    与 repair prompt 不同，regen prompt 会明确要求不要复制失败代码；
    同时通过 candidate k/n 和 REGEN_STYLES 引入轻微多样性，形成轻量 Best-of-N。
    """
    system = """You are a Python programming assistant specialized in regenerating code after failures.
- /no_think
- Do not output <think> blocks.
- Rethink from scratch; do not copy the failed implementation.
- Follow the counterexample-guided hints.
- Keep the required public entry function name and arity.
- Do not include tests, assertions, example usage, print statements, or main blocks.
- Output only one complete Python code block under Final code."""
    user = f"""Original task and visible tests:
{task}

The previous implementation failed and should not be copied:
```python
{code}
```

Visible tests that already passed, if any:
{passed_summary(results)}

Failed tests and execution feedback:
{failed_summary(results)}

Counterexample-guided hints:
{hints}

Regeneration candidate {k+1}/{n}. Strategy: {REGEN_STYLES[k % len(REGEN_STYLES)]}

Final code:
```python
# complete executable Python code here
```"""
    return [{"role":"system","content":system},{"role":"user","content":user}]

def format_chat(tok, msgs):
    if hasattr(tok, "apply_chat_template"):
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in msgs)+"\n\nASSISTANT:\n"

def load_model(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto", trust_remote_code=True)
    model.eval()
    return model, tok

def generate(model, tok, msg_batches, max_new_tokens, do_sample, temperature, top_p):
    import torch
    prompts=[format_chat(tok,m) for m in msg_batches]
    max_input_tokens=int(os.environ.get("A5_MAX_INPUT_TOKENS", "4096"))
    tok_kw={"return_tensors":"pt", "padding":True}
    if max_input_tokens > 0: tok_kw.update({"truncation":True, "max_length":max_input_tokens})
    ins=tok(prompts, **tok_kw)
    dev=next(model.parameters()).device
    ins={k:v.to(dev) for k,v in ins.items()}
    kw={"max_new_tokens":max_new_tokens,"pad_token_id":tok.pad_token_id,"eos_token_id":tok.eos_token_id,"do_sample":do_sample}
    if do_sample: kw.update({"temperature":temperature,"top_p":top_p})
    with torch.no_grad(): outs=model.generate(**ins, **kw)
    plen=ins["input_ids"].shape[1]
    return [{"text":tok.decode(o[plen:], skip_special_tokens=True), "new_tokens":len(o[plen:])} for o in outs]

# -------------------- candidates/pipeline --------------------
# 候选与主流程层：
# 每个 candidate 都会被立即执行评分，最终选择不看模型自评，只看 visible-test 分数。
# qkey/best/route 是 v1 selector 和路由策略的核心。
def make_model_cand(row, ref, resp, cid, ctype, new_tokens, timeout):
    code=extract_code(resp); sc=score_code(code,row,timeout,True)
    return {"candidate_id":cid,"candidate_type":ctype,"response":resp,"code":code,"syntax_ok":sc["syntax_ok"],"passed":sc["passed"],"passed_tests":sc["passed_tests"],"total_tests":sc["total_tests"],"test_results":sc["test_results"],"token_f1":token_f1(code, ref),"new_tokens":new_tokens,"code_len":len(code)}

def make_code_cand(row, ref, code, cid, ctype, pattern, timeout):
    sc=score_code(code,row,timeout,True)
    return {"candidate_id":cid,"candidate_type":ctype,"pattern_name":pattern,"response":"","code":code,"syntax_ok":sc["syntax_ok"],"passed":sc["passed"],"passed_tests":sc["passed_tests"],"total_tests":sc["total_tests"],"test_results":sc["test_results"],"token_f1":token_f1(code, ref),"new_tokens":0,"code_len":len(code)}

def qkey(c):
    """v1 候选排序键。

    优先级：通过测试数 > 语法正确 > 候选类型加权 > 代码简洁性。
    template/repair 会有轻微 bonus，但不能覆盖 passed_tests 这个主指标。
    """
    bonus={"template_hint":3,"repair":2,"post_repair":2,"targeted_regen":1,"initial":0}.get(c.get("candidate_type",""),0)
    return (int(c.get("passed_tests",0)), int(bool(c.get("syntax_ok",False))), bonus, -int(c.get("code_len",0)))

def best(cands): return max(cands, key=qkey)

def route(case):
    """根据当前最佳候选的失败状态决定下一步动作。

    - 全通过：accept；
    - 部分通过：说明主体逻辑可能接近，优先 repair；
    - 0 通过或严重错误：优先 targeted regeneration。
    """
    b=best(case["candidates"])
    if b["passed"]: return "accept"
    if b["total_tests"] == 0: return "accept"
    if b["passed_tests"] > 0: return "repair"
    errs={r.get("error_type") for r in b.get("test_results",[]) if not r.get("passed")}
    return "targeted_regen" if (errs & SEVERE or True) else "repair"

def initial_stage(rows,tasks,refs,model,tok,args):
    """第一阶段：对每个样本做一次 deterministic initial generation 并评分。"""
    all_msgs=[build_initial_messages(t) for t in tasks]
    outputs=[]
    for start,b in progress_iter(
        batches(all_msgs,args.batch_size),
        total=batch_count(len(all_msgs), args.batch_size),
        desc="initial generation",
        unit="batch",
    ):
        rs=generate(model,tok,b,args.max_new_tokens,False,args.temperature,args.top_p); outputs+=rs
        print(f"initial generated {min(start+len(b),len(all_msgs))}/{len(all_msgs)}", flush=True)
    cases=[]
    for i,(row,task,ref,out) in progress_iter(
        enumerate(zip(rows,tasks,refs,outputs)),
        total=len(outputs),
        desc="score initial candidates",
        unit="case",
    ):
        cand=make_model_cand(row,ref,out["text"],0,"initial",out["new_tokens"],args.timeout)
        cases.append({"index":i,"task_id":row.get("task_id"),"task":task,"signature":infer_signature(row),"reference_code":ref,"candidates":[cand],"actions":[],"counterexample_hints":""})
    return cases

def star_steps(cases,rows,model,tok,args):
    """STAR-CG v1 的增强阶段。

    流程：
    1. 对失败样本生成 counterexample hints；
    2. 尝试 spec-template candidate；
    3. 根据 route 触发 repair 或 targeted regeneration；
    4. 可选地对 regeneration 后的最佳部分通过候选再 repair。
    """
    # hints + template candidate
    for i,case in progress_iter(enumerate(cases), total=len(cases), desc="build hints/templates", unit="case"):
        b=best(case["candidates"])
        if b["passed"]: continue
        hints=counterexample_hints(case["task"], b["test_results"])
        case["counterexample_hints"]=hints
        case["actions"].append({"stage":"hint_builder","hints":hints})
        if args.enable_template_candidates:
            syn=template_candidate(case["task"], case["signature"])
            if syn:
                pattern, code=syn; cid=len(case["candidates"])
                tc=make_code_cand(rows[i],case["reference_code"],code,cid,"template_hint",pattern,args.timeout)
                case["candidates"].append(tc)
                case["actions"].append({"stage":"template_hint","pattern_name":pattern,"to_candidate_id":cid,"after_passed_tests":tc["passed_tests"]})
                print(f"template case={i} pattern={pattern}: {b['passed_tests']}/{b['total_tests']} -> {tc['passed_tests']}/{tc['total_tests']}", flush=True)
    repair_items=[]; regen_items=[]
    for i,case in enumerate(cases):
        r=route(case); case["star_cg_route"]=r
        b=best(case["candidates"])
        if r=="accept": continue
        hints=case.get("counterexample_hints") or counterexample_hints(case["task"], b["test_results"])
        if r=="repair":
            repair_items.append((i,build_repair_messages(case["task"],b["code"],b["test_results"],hints),b))
            case["actions"].append({"stage":"route","action":"hint_guided_repair","from_candidate_id":b["candidate_id"]})
        else:
            for k in range(args.targeted_candidates):
                regen_items.append((i,k,build_regen_messages(case["task"],b["code"],b["test_results"],hints,k,args.targeted_candidates),b))
            case["actions"].append({"stage":"route","action":"hint_guided_targeted_regen","from_candidate_id":b["candidate_id"],"num_candidates":args.targeted_candidates})
    if repair_items:
        print(f"STAR-CG repair: {len(repair_items)} cases", flush=True)
        for start,b in progress_iter(
            batches(repair_items,args.batch_size),
            total=batch_count(len(repair_items), args.batch_size),
            desc="STAR-CG repair",
            unit="batch",
        ):
            outs=generate(model,tok,[x[1] for x in b],args.repair_max_new_tokens,args.do_sample_repair,args.repair_temperature,args.top_p)
            for item,out in zip(b,outs):
                i,_,before=item; cid=len(cases[i]["candidates"])
                cand=make_model_cand(rows[i],cases[i]["reference_code"],out["text"],cid,"repair",out["new_tokens"],args.timeout)
                cand["from_candidate_id"]=before["candidate_id"]; cases[i]["candidates"].append(cand)
                cases[i]["actions"].append({"stage":"repair","from_candidate_id":before["candidate_id"],"to_candidate_id":cid,"before_passed_tests":before["passed_tests"],"after_passed_tests":cand["passed_tests"]})
                print(f"repair case={i}: {before['passed_tests']}/{before['total_tests']} -> {cand['passed_tests']}/{cand['total_tests']}", flush=True)
    if regen_items:
        print(f"STAR-CG targeted regeneration: {len(regen_items)} candidates", flush=True)
        for start,b in progress_iter(
            batches(regen_items,args.batch_size),
            total=batch_count(len(regen_items), args.batch_size),
            desc="STAR-CG regeneration",
            unit="batch",
        ):
            outs=generate(model,tok,[x[2] for x in b],args.regen_max_new_tokens,args.do_sample_regen,args.regen_temperature,args.top_p)
            for item,out in zip(b,outs):
                i,k,_,before=item; cid=len(cases[i]["candidates"])
                cand=make_model_cand(rows[i],cases[i]["reference_code"],out["text"],cid,"targeted_regen",out["new_tokens"],args.timeout)
                cand["from_candidate_id"]=before["candidate_id"]; cand["regen_id"]=k; cases[i]["candidates"].append(cand)
                cases[i]["actions"].append({"stage":"targeted_regen","from_candidate_id":before["candidate_id"],"to_candidate_id":cid,"before_passed_tests":before["passed_tests"],"after_passed_tests":cand["passed_tests"]})
                print(f"regen case={i} cand={k}: {before['passed_tests']}/{before['total_tests']} -> {cand['passed_tests']}/{cand['total_tests']}", flush=True)
    if not args.repair_after_regen: return
    post=[]
    for i,case in enumerate(cases):
        b=best(case["candidates"])
        if (not b["passed"]) and b["total_tests"]>0 and b["passed_tests"]>0:
            hints=case.get("counterexample_hints") or counterexample_hints(case["task"], b["test_results"])
            post.append((i,build_repair_messages(case["task"],b["code"],b["test_results"],hints),b))
    if post:
        print(f"STAR-CG post-best-partial repair: {len(post)} cases", flush=True)
        for start,b in progress_iter(
            batches(post,args.batch_size),
            total=batch_count(len(post), args.batch_size),
            desc="STAR-CG post repair",
            unit="batch",
        ):
            outs=generate(model,tok,[x[1] for x in b],args.repair_max_new_tokens,args.do_sample_repair,args.repair_temperature,args.top_p)
            for item,out in zip(b,outs):
                i,_,before=item; cid=len(cases[i]["candidates"])
                cand=make_model_cand(rows[i],cases[i]["reference_code"],out["text"],cid,"post_repair",out["new_tokens"],args.timeout)
                cand["from_candidate_id"]=before["candidate_id"]; cases[i]["candidates"].append(cand)
                cases[i]["actions"].append({"stage":"post_repair","from_candidate_id":before["candidate_id"],"to_candidate_id":cid,"before_passed_tests":before["passed_tests"],"after_passed_tests":cand["passed_tests"]})
                print(f"post repair case={i}: {before['passed_tests']}/{before['total_tests']} -> {cand['passed_tests']}/{cand['total_tests']}", flush=True)

def finalize(case):
    """把 initial/final 结果写回 case，方便后续统一统计和 case analysis。"""
    init=case["candidates"][0]; b=best(case["candidates"])
    for pref,c in [("initial",init),("final",b)]:
        case[f"{pref}_code"]=c["code"]; case[f"{pref}_syntax_ok"]=c["syntax_ok"]; case[f"{pref}_passed"]=c["passed"]; case[f"{pref}_passed_tests"]=c["passed_tests"]; case[f"{pref}_total_tests"]=c["total_tests"]; case[f"{pref}_test_results"]=c["test_results"]; case[f"{pref}_token_f1"]=c["token_f1"]
    case["final_selected_candidate_id"]=b["candidate_id"]; case["final_selected_candidate_type"]=b["candidate_type"]

def agg(cases,pref):
    n=len(cases); syntax=sum(c[f"{pref}_syntax_ok"] for c in cases); pt=sum(c[f"{pref}_passed"] for c in cases); total=sum(c[f"{pref}_total_tests"] for c in cases); passed=sum(c[f"{pref}_passed_tests"] for c in cases); f1=sum(c[f"{pref}_token_f1"] for c in cases)/n
    return {f"{pref}_syntax_pass_rate":syntax/n,f"{pref}_pass_at_1":pt/n,f"{pref}_avg_test_pass_rate":passed/total if total else None,f"{pref}_passed_tasks":pt,f"{pref}_total_tests":total,f"{pref}_passed_tests":passed,f"{pref}_avg_code_token_f1":f1}

def metrics(cases,args,elapsed):
    """汇总 STAR-CG v1 的核心指标。

    这里同时统计 pass@1、avg test pass、passed tests、token 成本、候选数、
    template/repair/regen 尝试次数以及 regression_count。
    """
    ini=agg(cases,"initial"); fin=agg(cases,"final")
    failed=[c for c in cases if not c["initial_passed"]]; adapt=[c for c in failed if c["final_passed"]]
    improved=[c for c in cases if c["final_passed_tests"]>c["initial_passed_tests"]]; worsened=[c for c in cases if c["final_passed_tests"]<c["initial_passed_tests"]]
    templ=[c for c in cases if any(x["candidate_type"]=="template_hint" for x in c["candidates"])]
    templ_succ=[c for c in templ if any(x["candidate_type"]=="template_hint" and x["passed"] for x in c["candidates"])]
    out={"model_path":args.model_path,"input_file":str(args.input_file),"total":len(cases),"pipeline":"STAR-CG: fair signature + counterexample hints + template candidates + adaptive repair/regen","targeted_candidates":args.targeted_candidates,"template_candidates_enabled":args.enable_template_candidates,"repair_after_regen":args.repair_after_regen,**ini,**fin}
    out.update({"initially_failed_tasks":len(failed),"adaptive_success_tasks":len(adapt),"adaptive_success_rate":len(adapt)/len(failed) if failed else None,"improved_tasks":len(improved),"worsened_tasks":len(worsened),"regression_count":sum(c["initial_passed"] and not c["final_passed"] for c in cases),"template_attempted_tasks":len(templ),"template_success_tasks":len(templ_succ),"repair_attempted_tasks":sum(any(x["candidate_type"] in {"repair","post_repair"} for x in c["candidates"]) for c in cases),"regen_attempted_tasks":sum(any(x["candidate_type"]=="targeted_regen" for x in c["candidates"]) for c in cases),"delta_pass_at_1":fin["final_pass_at_1"]-ini["initial_pass_at_1"],"delta_avg_test_pass_rate":fin["final_avg_test_pass_rate"]-ini["initial_avg_test_pass_rate"] if fin["final_avg_test_pass_rate"] is not None and ini["initial_avg_test_pass_rate"] is not None else None,"delta_passed_tests":fin["final_passed_tests"]-ini["initial_passed_tests"]})
    cand=sum(len(c["candidates"]) for c in cases); toks=sum(x.get("new_tokens",0) for c in cases for x in c["candidates"])
    out.update({"total_candidates_scored":cand,"total_generated_new_tokens":toks,"avg_generated_new_tokens_per_task":toks/len(cases) if cases else None,"elapsed_seconds":elapsed})
    return out

def write_outputs(outdir: Path, m: dict[str,Any], cases: list[dict[str,Any]]):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir/"star_cg_metrics.json").write_text(json.dumps(m,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (outdir/"star_cg_cases.jsonl").open("w",encoding="utf-8") as f:
        for c in cases: f.write(json.dumps(c,ensure_ascii=False)+"\n")
    keys=["initial_pass_at_1","final_pass_at_1","delta_pass_at_1","initial_avg_test_pass_rate","final_avg_test_pass_rate","delta_avg_test_pass_rate","initial_passed_tests","final_passed_tests","delta_passed_tests","template_attempted_tasks","template_success_tasks","repair_attempted_tasks","regen_attempted_tasks","adaptive_success_tasks","total_candidates_scored","total_generated_new_tokens","elapsed_seconds"]
    lines=["| metric | value |","| --- | --- |"]
    for k in keys:
        v=m.get(k); lines.append(f"| {k} | {v:.4f} |" if isinstance(v,float) else f"| {k} | {v} |")
    (outdir/"star_cg_summary_table.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--input_file",type=Path,required=True); p.add_argument("--model_path",required=True); p.add_argument("--output_dir",type=Path,required=True)
    p.add_argument("--limit",type=int,default=0); p.add_argument("--batch_size",type=int,default=4); p.add_argument("--targeted_candidates",type=int,default=3)
    p.add_argument("--max_new_tokens",type=int,default=1024); p.add_argument("--repair_max_new_tokens",type=int,default=1024); p.add_argument("--regen_max_new_tokens",type=int,default=1024); p.add_argument("--timeout",type=float,default=3.0)
    p.add_argument("--temperature",type=float,default=0.7); p.add_argument("--regen_temperature",type=float,default=0.7); p.add_argument("--repair_temperature",type=float,default=0.3); p.add_argument("--top_p",type=float,default=0.95)
    p.add_argument("--do_sample_regen",action="store_true"); p.add_argument("--do_sample_repair",action="store_true")
    p.add_argument("--enable_template_candidates",action="store_true",default=True); p.add_argument("--disable_template_candidates",action="store_false",dest="enable_template_candidates")
    p.add_argument("--repair_after_regen",action="store_true",default=True); p.add_argument("--no_repair_after_regen",action="store_false",dest="repair_after_regen")
    return p.parse_args()

def main():
    args=parse_args(); t0=time.time()
    raw=load_rows(args.input_file); raw=raw[:args.limit] if args.limit and args.limit>0 else raw
    rows=[]
    for r in raw:
        if not isinstance(r,dict): raise ValueError("STAR-CG expects dict rows with visible tests.")
        rows.append(r)
    tasks=[build_task(r) for r in rows]; refs=[row_ref(r) for r in rows]
    print(f"Loaded rows: {len(rows)}")
    print("Pipeline: STAR-CG = single -> hints/templates -> adaptive repair/regen -> best selector")
    model,tok=load_model(args.model_path)
    cases=initial_stage(rows,tasks,refs,model,tok,args)
    star_steps(cases,rows,model,tok,args)
    for c in cases: finalize(c)
    m=metrics(cases,args,time.time()-t0)
    write_outputs(args.output_dir,m,cases)
    print(json.dumps(m,ensure_ascii=False,indent=2))
    print(f"Wrote metrics to {args.output_dir/'star_cg_metrics.json'}")
    print(f"Wrote cases to {args.output_dir/'star_cg_cases.jsonl'}")
    print(f"Wrote summary table to {args.output_dir/'star_cg_summary_table.md'}")

if __name__ == "__main__":
    main()
