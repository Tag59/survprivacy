import json

import numpy as np
import pytest
from fake_gdc import FakeGDC, fake_id, serve

from survprivacy.data.gdc import build_plan, download
from survprivacy.data.tcga import load_tcga


def fetch(gdc, folder):
    with serve(gdc) as url:
        download(build_plan(url), folder, url, wait=0)
    return folder


def test_loaded_cohort_has_the_expected_values(tmp_path):
    gdc = FakeGDC()
    gdc.add_case("dead", dead=True, days=700, age=70, stage="Stage IIIC", race="asian")
    gdc.add_file("dead", [3.0, 0.0, 9.0, 9.0])
    gdc.add_case("alive", days=1000, age=50, stage="Stage IA", race=None)
    gdc.add_file("alive", [1.0, 7.0, 9.0, 9.0])
    cohort, _ = load_tcga(fetch(gdc, tmp_path))
    cohort = cohort.subset([fake_id("dead"), fake_id("alive")])

    assert cohort.time.tolist() == [700, 1000]  # last of several follow-ups
    assert cohort.event.tolist() == [True, False]
    assert cohort.covariates["age"].tolist() == [1.0, -1.0]
    assert cohort.covariates["stage"].tolist() == [2.0, 0.0]
    assert cohort.covariates["gene_ENSG00000000001.1"].tolist() == [2.0, 1.0]
    assert cohort.covariates["gene_ENSG00000000002.1"].tolist() == [0.0, 3.0]
    assert cohort.groups["stage"].tolist() == ["III", "I"]
    assert cohort.groups["race"].tolist() == ["asian", "not reported"]


def test_only_protein_coding_genes_are_kept_without_y_duplicates(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(4)
    cohort, _ = load_tcga(fetch(gdc, tmp_path))
    genes = [c for c in cohort.covariates if c.startswith("gene_")]
    assert genes == ["gene_ENSG00000000001.1", "gene_ENSG00000000002.1"]


def test_every_exclusion_is_counted_once(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(4)
    for name, changes in {
        "no-time": {"days": None},
        "zero-time": {"days": 0},
        "no-age": {"age": None},
        "stage-x": {"stage": "Stage X"},
        "no-stage": {"stage": None},
    }.items():
        gdc.add_case(name, **changes)
        gdc.add_file(name, [1, 1, 1, 1])
    gdc.add_case("no-expression", stage=None)
    cohort, exclusions = load_tcga(fetch(gdc, tmp_path))
    assert len(cohort) == 4
    assert exclusions == {
        "cases": 10,
        "no tumour expression": 1,
        "follow-up missing": 1,
        "follow-up not positive": 1,
        "age missing": 1,
        "stage missing or unusable": 2,
        "kept": 4,
    }


def test_cached_matrix_gives_the_same_cohort(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(6)
    folder = fetch(gdc, tmp_path)
    first, _ = load_tcga(folder)
    for file in (folder / "expression").iterdir():
        file.unlink()
    second, _ = load_tcga(folder)
    assert first.covariates.equals(second.covariates)


def test_cache_is_rebuilt_when_the_download_changes(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(3)
    load_tcga(fetch(gdc, tmp_path))
    gdc.add_case("new")
    gdc.add_file("new", [1, 2, 3, 4])
    cohort, _ = load_tcga(fetch(gdc, tmp_path))
    assert fake_id("new") in cohort.patient_id


def test_unknown_file_format_is_rejected(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(1)
    folder = fetch(gdc, tmp_path)
    name = json.loads((folder / "manifest.json").read_text())["files"][0]["file_id"]
    (folder / "expression" / f"{name}.tsv").write_text("gene\tvalue\nA\t1\n")
    with pytest.raises(ValueError, match="format"):
        load_tcga(folder)


def test_missing_download_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="survprivacy.data.gdc"):
        load_tcga(tmp_path)


def test_cohort_can_be_modelled(tmp_path):
    from survprivacy.models import CoxPH

    gdc = FakeGDC()
    gdc.add_patients(60)
    cohort, _ = load_tcga(fetch(gdc, tmp_path))
    risk = CoxPH(0.1).fit(cohort).predict_risk(cohort.covariates)
    assert np.isfinite(risk).all()


def other_cancer(stage):
    return {"ajcc_pathologic_stage": stage, "diagnosis_is_primary_disease": False}


def test_stage_is_that_of_the_primary_disease(tmp_path):
    gdc = FakeGDC()
    others = [other_cancer("Stage IV"), {"ajcc_pathologic_stage": "Stage III"}]
    gdc.add_case("p", stage="Stage IA", other_diagnoses=others)
    gdc.add_file("p", [1, 2, 3, 4])
    cohort, _ = load_tcga(fetch(gdc, tmp_path))
    assert cohort.groups["stage"].tolist() == ["I"]


def test_stage_of_another_cancer_is_not_a_substitute(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(2)
    gdc.add_case("p", stage=None, other_diagnoses=[other_cancer("Stage IV")])
    gdc.add_file("p", [1, 2, 3, 4])
    _, exclusions = load_tcga(fetch(gdc, tmp_path))
    assert exclusions["stage missing or unusable"] == 1


def test_download_made_before_the_primary_flag_is_rejected(tmp_path):
    gdc = FakeGDC()
    gdc.add_patients(2)
    folder = fetch(gdc, tmp_path)
    cases = json.loads((folder / "cases.json").read_text())
    for case in cases:
        for diagnosis in case["diagnoses"]:
            del diagnosis["diagnosis_is_primary_disease"]
    (folder / "cases.json").write_text(json.dumps(cases))
    with pytest.raises(ValueError, match="survprivacy.data.gdc"):
        load_tcga(folder)
