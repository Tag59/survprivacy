"""Each check must fail on a repository that breaks the rule it enforces."""

import json
import subprocess
import sys
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from survprivacy.figures import save_with_sources
from survprivacy.results import build_result, render_table

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import repo_checks  # noqa: E402

# Assembled at run time so that this file does not itself contain a barcode.
FAKE_BARCODE = "-".join(["TCGA", "A1", "Z9Z9"])


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / ".gitignore").write_text("/data/\n/reports/\n")
    (tmp_path / "README.md").write_text("# Demo\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def write_result(repo, **changes):
    values = [0.60, 0.62, 0.64, 0.66, 0.68]
    result = build_result("demo", [1, 2, 3, 4, 5], {"c_index": values}, config={})
    result.update(changes)
    (repo / "results").mkdir(exist_ok=True)
    (repo / "results" / "demo.json").write_text(json.dumps(result))
    return result


def test_clean_repository_passes(repo):
    assert repo_checks.run_all(repo) == []


@pytest.mark.parametrize("name", ["cohort.csv", "x/expr.PARQUET", "m.pkl", "t.tsv.gz"])
def test_data_file_is_reported(repo, name):
    path = repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("a,b\n")
    assert any(name in p for p in repo_checks.check_no_patient_data(repo))


def test_ignored_data_file_is_allowed(repo):
    (repo / "data").mkdir()
    (repo / "data" / "cohort.csv").write_text(FAKE_BARCODE)
    assert repo_checks.check_no_patient_data(repo) == []


@pytest.mark.parametrize("barcode", [FAKE_BARCODE, FAKE_BARCODE.lower()])
def test_barcode_in_file_is_reported(repo, barcode):
    (repo / "notes.md").write_text(f"patient {barcode}\n")
    assert any("notes.md" in p for p in repo_checks.check_no_patient_data(repo))


def test_barcode_placeholder_is_allowed(repo):
    (repo / "notes.md").write_text("barcodes look like TCGA-XX-XXXX\n")
    assert repo_checks.check_no_patient_data(repo) == []


def test_barcode_removed_from_tree_but_in_history_is_reported(repo):
    path = repo / "notes.md"
    path.write_text(FAKE_BARCODE)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "oops")
    git(repo, "rm", "-q", "notes.md")
    git(repo, "commit", "-qm", "remove")
    assert any("history" in p for p in repo_checks.check_no_patient_data(repo))


def test_data_file_removed_from_tree_but_in_history_is_reported(repo):
    (repo / "cohort.csv").write_text("a,b\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "oops")
    git(repo, "rm", "-q", "cohort.csv")
    git(repo, "commit", "-qm", "remove")
    assert any("history" in p for p in repo_checks.check_no_patient_data(repo))


def test_missing_ignore_rule_is_reported(repo):
    (repo / ".gitignore").write_text("/data/\n")
    assert any("reports/" in p for p in repo_checks.check_no_patient_data(repo))


def test_result_with_one_seed_is_reported(repo):
    write_result(repo, seeds=[42])
    assert any("demo.json" in p for p in repo_checks.check_published_numbers(repo))


def test_invalid_json_result_is_reported(repo):
    (repo / "results").mkdir()
    (repo / "results" / "demo.json").write_text("{")
    assert any("demo.json" in p for p in repo_checks.check_published_numbers(repo))


def test_readme_table_matching_its_result_passes(repo):
    table = render_table(write_result(repo))
    text = f"<!-- results:demo -->\n{table}\n<!-- /results -->\n"
    (repo / "README.md").write_text(text)
    assert repo_checks.check_published_numbers(repo) == []


def test_readme_table_differing_from_its_result_is_reported(repo):
    table = render_table(write_result(repo)).replace("0.640", "0.940")
    text = f"<!-- results:demo -->\n{table}\n<!-- /results -->\n"
    (repo / "README.md").write_text(text)
    assert any("README.md" in p for p in repo_checks.check_published_numbers(repo))


def test_readme_table_without_result_file_is_reported(repo):
    (repo / "README.md").write_text("<!-- results:ghost -->\nx\n<!-- /results -->\n")
    assert any("ghost" in p for p in repo_checks.check_published_numbers(repo))


@pytest.mark.parametrize("line", ["C-index: 0.71", "AUC of 0.52", "TPR 12.5%"])
def test_bare_metric_outside_a_table_is_reported(repo, line):
    (repo / "README.md").write_text(line + "\n")
    assert any("README.md:1" in p for p in repo_checks.check_published_numbers(repo))


def test_update_readme_rewrites_the_table(repo):
    write_result(repo)
    readme = repo / "README.md"
    readme.write_text("<!-- results:demo -->\nold\n<!-- /results -->\n")
    repo_checks.update_tables(repo)
    assert "old" not in readme.read_text()
    assert repo_checks.check_published_numbers(repo) == []


def save_figure(repo, name="fig.png"):
    figure, _ = plt.subplots(figsize=(1, 1))
    path = repo / "docs" / "figures" / name
    save_with_sources(figure, path, [repo / "results" / "demo.json"])
    plt.close(figure)
    return path


def test_figure_drawn_from_current_results_passes(repo):
    write_result(repo)
    save_figure(repo)
    assert repo_checks.check_published_numbers(repo) == []


def test_figure_older_than_its_results_is_reported(repo):
    write_result(repo)
    save_figure(repo)
    write_result(repo, config={"changed": True})
    assert any("fig.png" in p for p in repo_checks.check_published_numbers(repo))


def test_figure_without_declared_results_is_reported(repo):
    path = repo / "docs" / "figures" / "fig.png"
    path.parent.mkdir(parents=True)
    figure, _ = plt.subplots(figsize=(1, 1))
    figure.savefig(path)
    plt.close(figure)
    assert any("fig.png" in p for p in repo_checks.check_published_numbers(repo))


def test_readme_table_can_select_metrics(repo):
    write_result(repo)
    readme = repo / "README.md"
    readme.write_text("<!-- results:demo c_* -->\nold\n<!-- /results -->\n")
    repo_checks.update_tables(repo)
    assert "c_index" in readme.read_text()
    assert "<!-- results:demo c_* -->" in readme.read_text()
    assert repo_checks.check_published_numbers(repo) == []


@pytest.mark.parametrize("in_history", [False, True])
def test_gdc_identifier_is_reported(repo, in_history):
    (repo / "notes.md").write_text(f"case {uuid.uuid4()}\n")
    if in_history:
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "oops")
        git(repo, "rm", "-q", "notes.md")
        git(repo, "commit", "-qm", "remove")
    expected = "history" if in_history else "notes.md"
    problems = repo_checks.check_no_patient_data(repo)
    assert any(expected in p and "identifier" in p for p in problems)
