"""House and project convention checks (run by ``make conventions``).

Mechanical, not prose. Every check prints its findings and the script exits non-zero
if any finding is reported, so CI fails loudly. The checks:

1. no-em-dash        : no em dashes or en dashes in text files (use -, :, or reword).
2. uv-only           : no pip / conda / poetry invocations in Python or the Makefile.
3. notebook-naming   : notebooks are named 01_.. to 06_.. with lower_snake slugs.
4. metric-not-accuracy: the arena reports the label-aware panel and never ranks by
                        subset accuracy alone (the MULTILABEL-METRIC-NOT-ACCURACY rule).
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

TEXT_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".ipynb", ".txt", ".cfg"}
SKIP_DIRS = {
    ".git",
    ".venv",
    "outputs",
    "node_modules",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ty_cache",
    ".llm",
    ".agents",
    "agent",
}
EM_DASH = "\u2014"
EN_DASH = "\u2013"
FORBIDDEN_COMMANDS = (
    re.compile(r"\bpip[0-9]*\s+install\b"),
    re.compile(r"\bconda\s+(install|create|env|activate)\b"),
    re.compile(r"\bpoetry\s+(add|install|lock|run|shell)\b"),
)
NOTEBOOK_PATTERN = re.compile(r"^0[1-6]_[a-z0-9_]+\.ipynb$")


def iter_files(root: Path) -> list[Path]:
    """Walk the repo, pruning generated and ignored directories."""
    found: list[Path] = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            if (
                entry.name in SKIP_DIRS
                or entry.relative_to(REPO_ROOT).as_posix() == ".claude/skills"
            ):
                continue
            found.extend(iter_files(entry))
        else:
            found.append(entry)
    return found


def check_em_dashes(files: list[Path]) -> list[str]:
    findings: list[str] = []
    for path in files:
        if path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if EM_DASH in line or EN_DASH in line:
                rel = path.relative_to(REPO_ROOT)
                findings.append(f"em/en dash at {rel}:{number}")
    return findings


def check_uv_only(files: list[Path]) -> list[str]:
    findings: list[str] = []
    this_file = Path(__file__).resolve()
    for path in files:
        if path.resolve() == this_file:
            continue
        if path.suffix != ".py" and path.name != "Makefile":
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if any(pattern.search(line) for pattern in FORBIDDEN_COMMANDS):
                rel = path.relative_to(REPO_ROOT)
                findings.append(f"non-uv package command at {rel}:{number}: {line.strip()!r}")
    return findings


def check_notebook_naming() -> list[str]:
    notebooks_dir = REPO_ROOT / "notebooks"
    if not notebooks_dir.exists():
        return []
    findings: list[str] = []
    for path in sorted(notebooks_dir.glob("*.ipynb")):
        if ".nbconvert" in path.name or ".ipynb_checkpoints" in path.parts:
            continue
        if not NOTEBOOK_PATTERN.match(path.name):
            findings.append(f"notebook name breaks the 01..06 convention: {path.name}")
    return findings


def check_metric_not_accuracy() -> list[str]:
    from src.evaluation.comparison import RANKING_METRIC
    from src.metrics.multilabel_metrics import PANEL_METRICS

    findings: list[str] = []
    label_aware = {"hamming_loss", "micro_f1", "macro_f1", "sample_f1"}
    missing = label_aware - set(PANEL_METRICS)
    if missing:
        findings.append(f"arena panel is missing label-aware metrics: {sorted(missing)}")
    if RANKING_METRIC == "subset_accuracy":
        findings.append("arena ranks by subset accuracy alone, which the project forbids")
    return findings


def main() -> int:
    files = iter_files(REPO_ROOT)
    checks = {
        "no-em-dash": check_em_dashes(files),
        "uv-only": check_uv_only(files),
        "notebook-naming": check_notebook_naming(),
        "metric-not-accuracy": check_metric_not_accuracy(),
    }
    total = 0
    for name, findings in checks.items():
        if findings:
            total += len(findings)
            print(f"FAIL {name}: {len(findings)} finding(s)")
            for item in findings:
                print(f"  - {item}")
        else:
            print(f"ok   {name}")
    if total:
        print(f"\n{total} convention finding(s). Fix them before committing.")
        return 1
    print("\nAll convention checks passed with zero findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
