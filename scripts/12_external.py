import ast
import importlib.util
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SRC = ROOT / ".venv-ext" / "src"
GUARD = SRC / "quant-backtest-guard" / "scripts" / "quant_guard.py"
SEEDS = {"dev": 0, "test": 1000, "heldout": 2000}
PERTURB_TOOLS = ["futureleak", "peekahead"]
STATIC_TOOLS = ["quant_backtest_guard", "qtype"]
TOOLS = PERTURB_TOOLS + STATIC_TOOLS
PREAMBLE = "import numpy as np\nimport pandas as pd\n\n"


def _module_file(mod):
    p = ROOT / Path(*mod.split("."))
    if p.with_suffix(".py").exists():
        return p.with_suffix(".py")
    return p / "__init__.py"


def _index(path):
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    defs, imports = {}, {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defs[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    defs[t.id] = node
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("benchmarks"):
            for a in node.names:
                imports[a.asname or a.name] = (_module_file(node.module), a.name)
    return text, defs, imports


def collect_source(path, func):
    cache = {}
    seen = set()
    chunks = []

    def idx(p):
        if p not in cache:
            cache[p] = _index(p)
        return cache[p]

    def visit(p, name):
        if (p, name) in seen:
            return
        seen.add((p, name))
        text, defs, imports = idx(p)
        if name in imports:
            q, orig = imports[name]
            visit(q, orig)
            return
        node = defs.get(name)
        if node is None:
            return
        parts = [n for n in ast.iter_child_nodes(node) if n not in getattr(node, "decorator_list", [])]
        for part in parts:
            for sub in ast.walk(part):
                if isinstance(sub, ast.Name) and sub.id != name:
                    visit(p, sub.id)
        chunks.append(ast.get_source_segment(text, node))

    visit(Path(path).resolve(), func)
    return PREAMBLE + "\n\n".join(chunks) + "\n"


def _load_guard():
    spec = importlib.util.spec_from_file_location("quant_guard_ext", GUARD)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["quant_guard_ext"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_futureleak(c, px):
    import futureleak

    try:
        rep = futureleak.audit(c.fn, px, name=c.id)
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {str(exc)[:200]}"}
    v = rep.verdict
    status = {"leak": "leak", "causal": "clean"}.get(v, "inconclusive")
    return {"status": status, "detail": v}


def run_peekahead(c, px):
    from peekahead.pandas_adapter import check_frame

    try:
        rep = check_frame(c.fn, px)
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return {"status": "leak" if rep.leaked else "clean", "perturbation_errors": rep.errors, "calls": rep.calls}


def run_guard(src_file):
    g = _load_guard()
    try:
        _, findings = g.audit_python_source(str(src_file), src_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {str(exc)[:200]}"}
    if any(f.code == "SYNTAX_ERROR" for f in findings):
        return {"status": "error", "detail": "SYNTAX_ERROR"}
    errs = sorted({f.code for f in findings if f.severity == "ERROR"})
    warns = sorted({f.code for f in findings if f.severity == "WARN"})
    leak = any(e.startswith("LOOKAHEAD_") for e in errs)
    return {
        "status": "leak" if leak else "clean",
        "error_codes": errs,
        "warn_codes": warns,
        "warn_lookahead": any(w.startswith("LOOKAHEAD_") for w in warns),
        "warn_any": bool(warns),
    }


def run_qtype(src_file):
    from qtype.core.analyzer import QtypeAnalyzer

    try:
        vs = QtypeAnalyzer().check_source(src_file.read_text(encoding="utf-8"), filename=str(src_file))
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {str(exc)[:200]}"}
    if any(v.rule_id == "QT000" for v in vs):
        return {"status": "error", "detail": "QT000 syntax error"}
    rules = sorted({v.rule_id for v in vs})
    leak = any(v.rule_id in ("QT001", "QT002") for v in vs)
    warns = sorted({v.rule_id for v in vs if v.severity == "warning"})
    return {"status": "leak" if leak else "clean", "rules": rules, "warn_codes": warns, "warn_any": bool(warns)}


def work(args):
    cid, split = args
    from benchmarks.registry import load_all, panel

    c = next(x for x in load_all() if x.id == cid and x.split == split)
    px = panel(SEEDS[split])
    out = {"id": c.id, "cls": c.cls, "kind": c.kind, "split": c.split, "tools": {}}
    for name, fn in (("futureleak", run_futureleak), ("peekahead", run_peekahead)):
        t0 = time.time()
        r = fn(c, px.copy())
        r["seconds"] = round(time.time() - t0, 3)
        out["tools"][name] = r
    try:
        text = collect_source(c.path, c.func)
    except Exception as exc:
        text = None
        extract_err = f"{type(exc).__name__}: {exc}"
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / f"case_{c.id}.py"
        for name, fn in (("quant_backtest_guard", run_guard), ("qtype", run_qtype)):
            t0 = time.time()
            if text is None:
                r = {"status": "error", "detail": f"extract: {extract_err}"}
            else:
                f.write_text(text, encoding="utf-8")
                r = fn(f)
            r["seconds"] = round(time.time() - t0, 3)
            out["tools"][name] = r
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def count(rows, tool, kind):
    sel = [r["tools"][tool] for r in rows if r["kind"] == kind]
    out = {s: sum(1 for t in sel if t["status"] == s) for s in ("leak", "clean", "inconclusive", "error")}
    out["n"] = len(sel)
    return out


def summarize(rows, tool):
    m, c = count(rows, tool, "mutant"), count(rows, tool, "control")
    s = {
        "mutants": m,
        "controls": c,
        "recall": {"hits": m["leak"], "n": m["n"], "value": m["leak"] / m["n"] if m["n"] else None, "wilson95": wilson(m["leak"], m["n"])},
        "false_positives": {"flagged": c["leak"], "n": c["n"], "value": c["leak"] / c["n"] if c["n"] else None, "wilson95": wilson(c["leak"], c["n"])},
        "errors": {"mutants": m["error"], "controls": c["error"], "total": m["error"] + c["error"]},
        "inconclusive": {"mutants": m["inconclusive"], "controls": c["inconclusive"]},
    }
    per = {}
    for cls in sorted({r["cls"] for r in rows if r["kind"] == "mutant"}):
        sub = [r for r in rows if r["kind"] == "mutant" and r["cls"] == cls]
        h = sum(1 for r in sub if r["tools"][tool]["status"] == "leak")
        per[cls] = {"hits": h, "n": len(sub), "wilson95": wilson(h, len(sub))}
    s["recall_by_class"] = per
    if tool == "peekahead":
        s["clean_with_perturbation_errors"] = {
            k: sum(1 for r in rows if r["kind"] == k and r["tools"][tool]["status"] == "clean" and r["tools"][tool]["perturbation_errors"] > 0)
            for k in ("mutant", "control")
        }
    if tool in STATIC_TOOLS:
        s["warn_any"] = {
            k: sum(1 for r in rows if r["kind"] == k and r["tools"][tool].get("warn_any"))
            for k in ("mutant", "control")
        }
        if tool == "quant_backtest_guard":
            s["warn_lookahead"] = {
                k: sum(1 for r in rows if r["kind"] == k and r["tools"][tool].get("warn_lookahead"))
                for k in ("mutant", "control")
            }
    s["seconds_total"] = round(sum(r["tools"][tool]["seconds"] for r in rows), 2)
    return s


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def tool_commit(d):
    return subprocess.run(["git", "-C", str(SRC / d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def main():
    split = sys.argv[1]
    if split not in SEEDS:
        sys.exit("split must be dev, test or heldout")
    from benchmarks.registry import load_all

    ids = [c.id for c in load_all() if c.split == split]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(work, [(i, split) for i in ids]))
    rows.sort(key=lambda r: r["id"])

    notes = {
        "futureleak": "futureleak.audit(case.fn, px, name=id) with default settings (same engine as assert_causal, which raises on leak instead of returning a report). Report.verdict: leak -> leak, causal -> clean, inconclusive or non_deterministic -> inconclusive, AuditError/AlignmentError/any exception -> error. No output reshaping needed; case.fn returns a frame on the input index.",
        "peekahead": "peekahead.pandas_adapter.check_frame(case.fn, px) with default settings. Verdict is LeakReport.leaked; exceptions in the base call -> error. Exceptions on perturbed inputs are counted by the tool (errors) and do not change its verdict; a clean verdict with perturbation_errors > 0 is still recorded as clean and counted under clean_with_perturbation_errors. The adapter converts the frame to dict-of-lists and rebuilds a DataFrame for each call.",
        "quant_backtest_guard": "scripts/quant_guard.py audit_python_source on a temp file holding case.func plus transitively referenced module-level functions/assignments/classes in the benchmarks package (import-resolved), decorators stripped, numpy/pandas imports prepended. leak = any ERROR finding whose code starts with LOOKAHEAD_. SYNTAX_ERROR -> error. WARN findings are reported separately (warn_any, warn_lookahead) and do not count as leak.",
        "qtype": "QtypeAnalyzer().check_source on the same extracted temp file, all five default rules. leak = any QT001 or QT002 violation (both severity error). QT003/QT004/QT005 are warnings, reported separately under warn_any and not counted as leak. QT000 (syntax error) -> error.",
    }
    dirty = git("status", "--porcelain")
    manifest = {
        "script": "scripts/12_external.py",
        "split": split,
        "seed": SEEDS[split],
        "git_sha": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(dirty),
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "futureleak", "peekahead", "qtype")},
        "tools": {
            "futureleak": {"version": metadata.version("futureleak"), "commit": tool_commit("futureleak"), "url": "https://github.com/Ubaid0786/futureleak"},
            "peekahead": {"version": metadata.version("peekahead"), "commit": tool_commit("peekahead"), "url": "https://github.com/arielb57/peekahead"},
            "quant_backtest_guard": {"version": "unversioned (single script)", "commit": tool_commit("quant-backtest-guard"), "url": "https://github.com/Tomsabay/quant-backtest-guard"},
            "qtype": {"version": metadata.version("qtype"), "commit": tool_commit("qtype"), "url": "https://github.com/VernonOY/qtype"},
        },
        "workers": 12,
        "wall_seconds": round(time.time() - t0, 1),
        "n_cases": len(rows),
    }
    metrics = {"adapter_notes": notes, "tools": {t: summarize(rows, t) for t in TOOLS}, "rows": rows}
    out = ROOT / "results" / f"external_{split}.json"
    out.write_text(json.dumps({"manifest": manifest, "metrics": metrics}, indent=2), encoding="utf-8")
    for t in TOOLS:
        s = metrics["tools"][t]
        print(t, "recall", s["recall"]["hits"], "/", s["recall"]["n"], "FP", s["false_positives"]["flagged"], "/", s["false_positives"]["n"], "err", s["errors"], "inc", s["inconclusive"], flush=True)
    print("wall", manifest["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
