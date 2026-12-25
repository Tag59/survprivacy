import json

import pytest

from survprivacy.benchmark import main, run_benchmark
from survprivacy.results import validate_result

SEEDS = [7, 21, 33, 48, 59]


@pytest.fixture(scope="module")
def result():
    return run_benchmark(SEEDS, n=300)


def test_benchmark_output_is_publishable(result):
    assert validate_result(result) == []
    assert result["seeds"] == SEEDS


def test_seeds_change_the_outcome(result):
    assert len(set(result["metrics"]["c_index_test"]["per_seed"])) == len(SEEDS)


def test_same_seeds_reproduce_the_same_numbers(result):
    assert run_benchmark(SEEDS, n=300)["metrics"] == result["metrics"]


def test_model_is_informative_and_does_not_beat_the_oracle(result):
    test = result["metrics"]["c_index_test"]
    oracle = result["metrics"]["c_index_oracle"]
    assert test["mean"] > 0.6
    # Beating the true risk score on average would reveal train/test leakage.
    assert test["mean"] < oracle["mean"] + oracle["std"]


def test_command_line_writes_a_replayable_result(tmp_path):
    output = tmp_path / "out.json"
    seeds = [str(s) for s in SEEDS]
    main(["--seeds", *seeds, "--n", "200", "--output", str(output)])
    saved = json.loads(output.read_text())
    assert saved["seeds"] == SEEDS
    assert saved["config"]["n"] == 200
    assert "lifelines" in saved["environment"]


def test_command_line_draws_fresh_seeds_by_default(tmp_path):
    drawn = []
    for name in ("a.json", "b.json"):
        main(["--n-seeds", "5", "--n", "150", "--output", str(tmp_path / name)])
        drawn.append(json.loads((tmp_path / name).read_text())["seeds"])
    assert drawn[0] != drawn[1]
