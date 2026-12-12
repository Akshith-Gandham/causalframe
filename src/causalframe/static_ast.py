"""Static AST baseline: pattern rules from public linters, following calls into helpers.

Rules mirror the public rule lists of quant-backtest-guard, qtype and lookahead-bias-checker
(negative shift, bfill, centered rolling, full-sample scaler/statistics, forward merge_asof,
shuffled splits, future indexing) plus call-following into module-level and sibling-module helpers.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

ROLLING_NAMES = {"rolling", "expanding", "ewm", "groupby", "cumsum", "cumprod", "cummax", "cummin"}
STAT_NAMES = {"mean", "std", "var", "median", "max", "min", "quantile", "sum"}
SCALER_RE = re.compile(r"(Scaler|PCA|Normalizer|PowerTransformer|QuantileTransformer|SelectK)")
FORWARD_NAME_RE = re.compile(r"^(fwd|forward|next|future|target|label)", re.IGNORECASE)
SHIFT_FUNCS = {"shift", "pct_change", "diff"}


@dataclass(frozen=True)
class Finding:
    """One rule hit."""

    rule: str
    line: int
    where: str


def _neg_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return isinstance(node.operand, ast.Constant | ast.Name | ast.Attribute | ast.Call)
    return isinstance(node, ast.Constant) and isinstance(node.value, int | float) and node.value < 0


def _kw(call: ast.Call, name: str) -> ast.AST | None:
    for k in call.keywords:
        if k.arg == name:
            return k.value
    return None


def _chain_has(node: ast.AST, names: set[str]) -> bool:
    while True:
        if isinstance(node, ast.Call):
            node = node.func
        elif isinstance(node, ast.Attribute):
            if node.attr in names:
                return True
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        else:
            return False


def _const(node: ast.AST | None, value: object) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


class _Scanner(ast.NodeVisitor):
    def __init__(self, where: str) -> None:
        self.where = where
        self.out: list[Finding] = []
        self.calls: list[str] = []
        self.assigned_forward: set[str] = set()
        self.scalers: set[str] = set()
        self.returned: set[str] = set()

    def hit(self, rule: str, node: ast.AST) -> None:
        self.out.append(Finding(rule, getattr(node, "lineno", 0), self.where))

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        attr = f.attr if isinstance(f, ast.Attribute) else None
        name = f.id if isinstance(f, ast.Name) else None
        if name:
            self.calls.append(name)
        if attr in SHIFT_FUNCS or name in SHIFT_FUNCS:
            arg = node.args[0] if node.args else _kw(node, "periods")
            if arg is not None and _neg_literal(arg):
                self.hit("NEG_SHIFT", node)
        if attr in {"bfill", "backfill"}:
            self.hit("BFILL", node)
        if _kw(node, "method") is not None:
            m = _kw(node, "method")
            if isinstance(m, ast.Constant) and str(m.value) in {"bfill", "backfill"}:
                self.hit("BFILL", node)
        if attr == "rolling" and _const(_kw(node, "center"), True):
            self.hit("CENTERED", node)
        if (attr == "roll" or name == "roll") and len(node.args) >= 2 and _neg_literal(node.args[1]):
            self.hit("NEG_ROLL", node)
        if attr == "merge_asof" or name == "merge_asof":
            d = _kw(node, "direction")
            if isinstance(d, ast.Constant) and d.value in {"forward", "nearest"}:
                self.hit("FWD_ASOF", node)
        if attr == "resample":
            lab = _kw(node, "label")
            if isinstance(lab, ast.Constant) and lab.value == "right":
                self.hit("RESAMPLE_RIGHT", node)
        if name == "train_test_split" or attr == "train_test_split":
            sh = _kw(node, "shuffle")
            if sh is None or _const(sh, True):
                self.hit("SHUFFLE_SPLIT", node)
        if name == "KFold" or attr == "KFold" or name == "ShuffleSplit":
            sh = _kw(node, "shuffle")
            if _const(sh, True) or name == "ShuffleSplit":
                self.hit("SHUFFLE_SPLIT", node)
        if attr in {"cross_val_predict", "cross_val_score"} or name in {
            "cross_val_predict",
            "cross_val_score",
        }:
            cv = _kw(node, "cv")
            if cv is None or isinstance(cv, ast.Constant):
                self.hit("SHUFFLE_SPLIT", node)
        if attr in {"fit", "fit_transform"} and node.args:
            tgt = f.value if isinstance(f, ast.Attribute) else None
            if isinstance(tgt, ast.Name) and tgt.id in self.scalers:
                a0 = node.args[0]
                if not isinstance(a0, ast.Subscript):
                    self.hit("FULL_FIT", node)
            a0 = node.args[0]
            is_plain = isinstance(a0, ast.Name | ast.Attribute)
            if is_plain and isinstance(tgt, ast.Call) and SCALER_RE.search(ast.unparse(tgt)):
                self.hit("FULL_FIT", node)
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        for side in (node.left, node.right):
            if isinstance(side, ast.Call) and isinstance(side.func, ast.Attribute):
                a = side.func.attr
                if (
                    a in STAT_NAMES
                    and not _chain_has(side.func.value, ROLLING_NAMES)
                    and not isinstance(side.func.value, ast.Subscript)
                    and _kw(side, "axis") is None
                    and (not side.args or a == "quantile")
                ):
                    self.hit("GLOBAL_STAT", side)
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        for side in [node.left, *node.comparators]:
            if (
                isinstance(side, ast.Call)
                and isinstance(side.func, ast.Attribute)
                and side.func.attr in STAT_NAMES
                and not _chain_has(side.func.value, ROLLING_NAMES)
                and _kw(side, "axis") is None
                and (not side.args or side.func.attr == "quantile")
            ):
                self.hit("GLOBAL_STAT", side)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        sl = node.slice
        if (
            isinstance(sl, ast.BinOp)
            and isinstance(sl.op, ast.Add)
            and isinstance(sl.right, ast.Constant)
            and isinstance(sl.right.value, int)
            and sl.right.value > 0
            and isinstance(sl.left, ast.Name)
        ):
            self.hit("FUTURE_INDEX", node)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for t in node.targets:
            if isinstance(t, ast.Name) and FORWARD_NAME_RE.match(t.id):
                self.assigned_forward.add(t.id)
            is_ctor = isinstance(node.value, ast.Call) and SCALER_RE.search(
                ast.unparse(node.value.func)
            )
            if isinstance(t, ast.Name) and is_ctor:
                self.scalers.add(t.id)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            for n in ast.walk(node.value):
                if isinstance(n, ast.Name):
                    self.returned.add(n.id)
        self.generic_visit(node)


def _functions(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _imports(tree: ast.Module, root: Path) -> dict[str, tuple[Path, str]]:
    out: dict[str, tuple[Path, str]] = {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.module:
            p = root / (n.module.replace(".", "/") + ".py")
            if p.exists():
                for a in n.names:
                    out[a.asname or a.name] = (p, a.name)
    return out


def scan(path: str | Path, func: str, root: str | Path = ".", depth: int = 3) -> list[Finding]:
    """Scan `func` in `path`, following calls to module-level and imported repo functions."""
    root = Path(root)
    seen: set[tuple[Path, str]] = set()
    findings: list[Finding] = []

    def go(p: Path, fname: str, d: int) -> None:
        key = (p.resolve(), fname)
        if key in seen or d < 0:
            return
        seen.add(key)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        fns = _functions(tree)
        if fname not in fns:
            return
        sc = _Scanner(f"{p.name}:{fname}")
        sc.visit(fns[fname])
        findings.extend(sc.out)
        if sc.assigned_forward & sc.returned:
            findings.append(Finding("FORWARD_VAR_RETURNED", fns[fname].lineno, sc.where))
        imps = _imports(tree, root)
        for c in sc.calls:
            if c in fns and c != fname:
                go(p, c, d - 1)
            elif c in imps:
                go(imps[c][0], imps[c][1], d - 1)

    go(Path(path), func, depth)
    return findings
