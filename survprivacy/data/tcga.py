"""Build a cohort from the TCGA-BRCA files downloaded by survprivacy.data.gdc."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from survprivacy.data.cohort import Cohort
from survprivacy.data.gdc import DEFAULT_FOLDER

_STAGE = re.compile(r"Stage (IV|III|II|I)[ABC]?")
_STAGES = ["I", "II", "III", "IV"]
_COLUMNS = ["gene_id", "gene_type", "tpm_unstranded"]


def load_tcga(folder: Path = DEFAULT_FOLDER) -> tuple[Cohort, dict[str, int]]:
    """Return the cohort and how many patients each exclusion removed.

    Covariates are age (per 10 years, centred on 60), stage (0 to 3) and one column per
    protein-coding gene, as ``log2(TPM + 1)``. Nothing here is estimated from the cohort:
    selecting and scaling genes belongs to the model, on its training patients only.

    A patient is counted under the first exclusion that applies.
    """
    folder = Path(folder)
    if not (folder / "manifest.json").is_file():
        raise FileNotFoundError(
            f"no complete download in {folder}: run python -m survprivacy.data.gdc"
        )
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    cases = json.loads((folder / "cases.json").read_text("utf-8"))
    if not any(_primary_diagnosis(case) for case in cases):
        raise ValueError(
            "no diagnosis is marked as the primary disease: run "
            "python -m survprivacy.data.gdc --yes again to refresh the clinical records"
        )
    genes, matrix = _load_expression(folder, manifest["files"])
    row_of = {file["case_id"]: row for row, file in enumerate(manifest["files"])}

    clinical = pd.DataFrame([_read_case(case) for case in cases])
    clinical = clinical.sort_values("patient_id", ignore_index=True)
    time = pd.to_numeric(clinical["time"])
    counts, kept = {"cases": len(clinical)}, np.ones(len(clinical), dtype=bool)
    for reason, excluded in {
        "no tumour expression": ~clinical["patient_id"].isin(row_of),
        "follow-up missing": time.isna(),
        "follow-up not positive": time <= 0,
        "age missing": clinical["age"].isna(),
        "stage missing or unusable": clinical["stage"].isna(),
    }.items():
        counts[reason] = int((kept & excluded).sum())
        kept &= ~excluded.to_numpy()
    counts["kept"] = int(kept.sum())

    clinical = clinical[kept].reset_index(drop=True)
    age = clinical["age"].astype(float)
    rows = [row_of[patient] for patient in clinical["patient_id"]]
    expression = pd.DataFrame(
        matrix[rows].astype(float), columns=[f"gene_{gene}" for gene in genes]
    )
    basics = pd.DataFrame(
        {
            "age": (age - 60) / 10,
            "stage": clinical["stage"].map(_STAGES.index).astype(float),
        }
    )
    cohort = Cohort(
        covariates=pd.concat([basics, expression], axis=1),
        time=clinical["time"].to_numpy(dtype=float),
        event=clinical["dead"].to_numpy(dtype=bool),
        patient_id=clinical["patient_id"].to_numpy(dtype=str),
        groups=pd.DataFrame(
            {
                "stage": clinical["stage"],
                "age_band": np.where(age < 50, "<50", np.where(age < 70, "50-69", "70+")),
                "race": clinical["race"],
            }
        ),
    )
    return cohort, counts


def _primary_diagnosis(case: dict) -> dict:
    """Return the diagnosis the cohort is about.

    The GDC also lists earlier and later cancers, metastases and recurrences, in no
    particular order, and some have a stage of their own.
    """
    for diagnosis in case.get("diagnoses") or []:
        if diagnosis.get("diagnosis_is_primary_disease") is True:
            return diagnosis
    return {}


def _read_case(case: dict) -> dict:
    person = case.get("demographic") or {}
    diagnoses = case.get("diagnoses") or []
    dead = person.get("vital_status") == "Dead"
    if dead:
        time = person.get("days_to_death")
    else:
        # The last contact is spread over several records, often not in the diagnosis.
        contacts = [d.get("days_to_last_follow_up") for d in diagnoses]
        contacts += [f.get("days_to_follow_up") for f in case.get("follow_ups") or []]
        time = max((c for c in contacts if c is not None), default=None)
    stage = _STAGE.fullmatch(_primary_diagnosis(case).get("ajcc_pathologic_stage") or "")
    return {
        "patient_id": case["case_id"],
        "dead": dead,
        "time": time,
        "age": person.get("age_at_index"),
        "stage": stage[1] if stage else None,
        "race": person.get("race") or "not reported",
    }


def _load_expression(folder: Path, files: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return gene identifiers and log2(TPM + 1), one row per file, cached on disk."""
    cache = folder / "expression.npz"
    key = hashlib.sha256(json.dumps(files).encode()).hexdigest()
    if cache.is_file():
        with np.load(cache) as stored:
            if stored["key"] == key:
                return stored["genes"], stored["matrix"]

    genes, rows = None, []
    for file in files:
        gene_ids, tpm = _read_expression(folder / "expression" / f"{file['file_id']}.tsv")
        if genes is not None and not np.array_equal(genes, gene_ids):
            raise ValueError("expression files do not list the same genes")
        genes = gene_ids
        rows.append(np.log2(tpm + 1).astype(np.float32))
    matrix = np.stack(rows)
    np.savez(cache, key=key, genes=genes, matrix=matrix)
    return genes, matrix


def _read_expression(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        table = pd.read_csv(path, sep="\t", comment="#", usecols=_COLUMNS)
    except ValueError as error:
        raise ValueError(f"unexpected expression file format: {error}") from error
    # Also drops the four summary rows, which have no gene type. PAR_Y rows repeat genes
    # shared by the X and Y chromosomes.
    coding = table["gene_type"] == "protein_coding"
    table = table[coding & ~table["gene_id"].str.endswith("_PAR_Y")]
    return (
        table["gene_id"].to_numpy(dtype=str),
        table["tpm_unstranded"].to_numpy(dtype=float),
    )
