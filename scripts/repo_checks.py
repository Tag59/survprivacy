"""Repository rules: no patient data, and no published number without its variance.

Usage: python scripts/repo_checks.py [--update-tables]
"""

import json
import re
import subprocess
import sys
from pathlib import Path

from survprivacy.figures import digest, read_sources
from survprivacy.results import render_table, validate_result

DATA_SUFFIXES = {
    ".csv", ".tsv", ".parquet", ".feather", ".arrow", ".h5", ".hdf5", ".h5ad", ".loom",
    ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".pt", ".pth", ".rds", ".rdata",
    ".xls", ".xlsx", ".maf", ".vcf", ".bam", ".db", ".sqlite", ".gz", ".bz2", ".xz",
    ".zip", ".tar", ".tgz",
}  # fmt: skip
IGNORED_DIRS = ("data/", "reports/")

# TCGA participant barcode; the documentation placeholder TCGA-XX-XXXX is allowed.
BARCODE = re.compile(r"TCGA-(?!XX-XXXX)[A-Z0-9]{2}-[A-Z0-9]{4}", re.IGNORECASE)

# The GDC names patients and files by UUID; nothing else in this project uses them.
GDC_IDENTIFIER = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
IDENTIFIERS = {"TCGA barcode": BARCODE, "GDC identifier": GDC_IDENTIFIER}

# <!-- results:FILE [METRIC_PATTERN] -->
TABLE = re.compile(
    r"<!-- results:([\w-]+)(?: (\S+))? -->\n(.*?)\n<!-- /results -->", re.DOTALL
)
BARE_METRIC = re.compile(
    r"\b(c-?index|concordance|auc|tpr)\b.{0,40}?\d*\.\d+", re.IGNORECASE
)
# "TPR at 0.1% and 1% FPR" names an operating point, not a measurement.
OPERATING_POINT = re.compile(r"[\d.]+%( and [\d.]+%)? FPR", re.IGNORECASE)


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, encoding="utf-8",
        errors="replace",
    )  # fmt: skip
    return done.stdout


def _is_data_file(name: str) -> bool:
    return Path(name).suffix.lower() in DATA_SUFFIXES


def _identifiers_in(text: str) -> list[str]:
    return [kind for kind, pattern in IDENTIFIERS.items() if pattern.search(text)]


def check_no_patient_data(root: Path) -> list[str]:
    """Check files Git tracks or would add, then every commit on every branch."""
    problems = []
    listed = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in sorted(filter(None, listed.split("\0"))):
        path = root / name
        if _is_data_file(name):
            problems.append(f"{name}: data files must not be in the repository")
        text = path.read_text("utf-8", errors="replace") if path.is_file() else ""
        problems += [f"{name}: contains a {kind}" for kind in _identifiers_in(text)]

    added = _git(root, "log", "--all", "--diff-filter=AR", "--name-only", "--format=")
    for name in sorted(set(filter(_is_data_file, added.splitlines()))):
        problems.append(f"history: data file {name} was committed")
    history = _git(root, "log", "--all", "-p", "--text", "--format=%B")
    problems += [f"history: a commit contains a {k}" for k in _identifiers_in(history)]

    for directory in IGNORED_DIRS:
        probe = ["git", "check-ignore", "-q", f"{directory}probe"]
        if subprocess.run(probe, cwd=root).returncode != 0:
            problems.append(f"{directory} is not ignored by Git")
    return problems


def _published_documents(root: Path) -> list[Path]:
    """README and docs, minus working notes (journal and milestone plans)."""
    docs = [
        path
        for path in sorted((root / "docs").glob("**/*.md"))
        if path.name != "journal.md" and not path.name.startswith("plan-")
    ]
    return [root / "README.md", *docs]


def _is_current_figure(path: Path, results: Path) -> bool:
    """Compare the result digests stored in a PNG with the files they came from."""
    try:
        sources = read_sources(path)
    except (OSError, ValueError):
        return False
    return bool(sources) and all(
        (results / name).is_file() and digest(results / name) == expected
        for name, expected in sources.items()
    )


def check_published_numbers(root: Path) -> list[str]:
    """Check result files, the tables built from them, and stray metric values."""
    problems, tables = [], {}
    for path in sorted((root / "results").glob("**/*.json")):
        name = path.relative_to(root).as_posix()
        try:
            result = json.loads(path.read_text("utf-8"))
        except json.JSONDecodeError as error:
            problems.append(f"{name}: invalid JSON ({error})")
            continue
        found = validate_result(result)
        problems += [f"{name}: {problem}" for problem in found]
        if not found:
            tables[path.stem] = result

    for path in _published_documents(root):
        name, text = path.relative_to(root).as_posix(), path.read_text("utf-8")
        for match in TABLE.finditer(text):
            if match[1] not in tables:
                problems.append(f"{name}: no valid result file for table {match[1]}")
            elif match[3] != render_table(tables[match[1]], match[2] or "*"):
                problems.append(f"{name}: table {match[1]} differs from its result file")
        # Blank out tables but keep line numbers.
        prose = TABLE.sub(lambda match: "\n" * match[0].count("\n"), text)
        for number, line in enumerate(prose.splitlines(), start=1):
            if BARE_METRIC.search(OPERATING_POINT.sub("", line)):
                problems.append(f"{name}:{number}: metric value outside a results table")

    for path in sorted((root / "docs" / "figures").glob("**/*")):
        if path.is_file() and not _is_current_figure(path, root / "results"):
            name = path.relative_to(root).as_posix()
            problems.append(f"{name}: not drawn from the current result files")
    return problems


def update_tables(root: Path) -> None:
    """Rewrite every results table from its result file."""

    def fresh(match: re.Match) -> str:
        path = root / "results" / f"{match[1]}.json"
        table = render_table(json.loads(path.read_text("utf-8")), match[2] or "*")
        opening = match[0].split("\n", 1)[0]
        return f"{opening}\n{table}\n<!-- /results -->"

    for path in _published_documents(root):
        path.write_text(TABLE.sub(fresh, path.read_text("utf-8")), "utf-8")


def run_all(root: Path) -> list[str]:
    return check_no_patient_data(root) + check_published_numbers(root)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    if "--update-tables" in sys.argv[1:]:
        update_tables(root)
    problems = run_all(root)
    for problem in problems:
        print(f"FAIL {problem}")
    if not problems:
        print("OK   no patient data; every published number has its variance")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
