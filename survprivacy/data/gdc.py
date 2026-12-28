"""Download open-access TCGA-BRCA data from the NCI Genomic Data Commons.

Usage: python -m survprivacy.data.gdc [--yes]

Without --yes, only shows what would be downloaded. Files are checked against the MD5 sums
published by the GDC, and a run that was interrupted picks up where it stopped.

Only open-access files are ever requested, and TCGA barcodes are not. The data still
describe real people: never commit them, share them, or try to find out who they are.
"""

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GDC_URL = "https://api.gdc.cancer.gov"
PROJECT = "TCGA-BRCA"
DEFAULT_FOLDER = Path("data/tcga-brca")

_FILE_FILTERS = {
    "cases.project.project_id": PROJECT,
    "access": "open",
    "data_type": "Gene Expression Quantification",
    "analysis.workflow_type": "STAR - Counts",
    "cases.samples.sample_type": "Primary Tumor",
}
_FILE_FIELDS = [
    "file_id",
    "access",
    "md5sum",
    "file_size",
    "cases.case_id",
    "cases.samples.sample_type",
    "cases.samples.preservation_method",
]
_CASE_FIELDS = [
    "case_id",
    "demographic.vital_status",
    "demographic.days_to_death",
    "demographic.age_at_index",
    "demographic.race",
    "demographic.gender",
    "diagnoses.ajcc_pathologic_stage",
    "diagnoses.diagnosis_is_primary_disease",
    "diagnoses.days_to_last_follow_up",
    "follow_ups.days_to_follow_up",
]
_IDENTIFIER = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_ATTEMPTS = 4


class DownloadError(RuntimeError):
    """The GDC gave an answer that cannot be trusted or completed."""


def _request(url: str, body: dict | None = None) -> bytes:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return answer.read()


def _search(
    url: str, endpoint: str, filters: dict[str, str], fields: list[str], page_size: int
) -> list[dict]:
    query = {
        "filters": {
            "op": "and",
            "content": [
                {"op": "=", "content": {"field": field, "value": value}}
                for field, value in filters.items()
            ],
        },
        "fields": ",".join(fields),
        "size": page_size,
    }
    data = json.loads(_request(f"{url}/{endpoint}", query))["data"]
    total = data["pagination"]["total"]
    if len(data["hits"]) != total:
        raise DownloadError(f"{endpoint}: got {len(data['hits'])} of {total} records")
    return data["hits"]


def _check_identifier(value: str) -> str:
    """Identifiers become file names, so refuse anything but a plain UUID."""
    if not _IDENTIFIER.fullmatch(value):
        raise DownloadError("the GDC returned an unexpected file or case identifier")
    return value


def build_plan(url: str = GDC_URL, *, page_size: int = 5000) -> dict:
    """List one tumour expression file per patient, without downloading anything.

    Some patients have several files. Frozen tissue is preferred to FFPE, whose RNA is
    degraded; remaining ties are settled by file identifier, so the choice is stable.
    """
    hits = _search(url, "files", _FILE_FILTERS, _FILE_FIELDS, page_size)
    if any(hit["access"] != "open" for hit in hits):
        raise PermissionError("the GDC listed a file that is not open access: stopping")

    def preference(hit: dict) -> tuple[bool, str]:
        samples = hit["cases"][0]["samples"]
        ffpe = any(s.get("preservation_method") == "FFPE" for s in samples)
        return ffpe, hit["file_id"]

    chosen = {}
    for hit in sorted(hits, key=preference):
        case_id = _check_identifier(hit["cases"][0]["case_id"])
        file = {
            "file_id": _check_identifier(hit["file_id"]),
            "case_id": case_id,
            "md5sum": hit["md5sum"],
            "file_size": hit["file_size"],
        }
        chosen.setdefault(case_id, file)
    release = json.loads(_request(f"{url}/status"))["data_release"]
    return {
        "project": PROJECT,
        "data_release": release,
        "files": sorted(chosen.values(), key=lambda file: file["file_id"]),
    }


def _is_complete(path: Path, md5sum: str) -> bool:
    return path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == md5sum


def _fetch(file: dict, folder: Path, url: str, wait: float) -> None:
    path = folder / f"{file['file_id']}.tsv"
    if _is_complete(path, file["md5sum"]):
        return
    problem = ""
    for attempt in range(_ATTEMPTS):
        time.sleep(wait * attempt)
        try:
            content = _request(f"{url}/data/{file['file_id']}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            problem = str(error)
            continue
        if hashlib.md5(content).hexdigest() == file["md5sum"]:
            partial = path.with_suffix(".part")
            partial.write_bytes(content)
            partial.replace(path)
            return
        problem = "wrong checksum"
    path.unlink(missing_ok=True)
    raise DownloadError(f"one file failed after {_ATTEMPTS} attempts: {problem}")


def download(plan: dict, folder: Path, url: str = GDC_URL, *, wait: float = 5) -> None:
    """Fetch the planned files and the clinical records into ``folder``.

    The manifest is written last: if it exists, the download is complete.
    """
    expression = folder / "expression"
    expression.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").unlink(missing_ok=True)
    pool = ThreadPoolExecutor(4)
    try:
        jobs = [
            pool.submit(_fetch, file, expression, url, wait) for file in plan["files"]
        ]
        for done, job in enumerate(jobs, start=1):
            job.result()
            if done % 100 == 0:
                print(f"{done} of {len(jobs)} files ready", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)

    cases = _search(url, "cases", {"project.project_id": PROJECT}, _CASE_FIELDS, 5000)
    (folder / "cases.json").write_text(json.dumps(cases), "utf-8")
    (folder / "manifest.json").write_text(json.dumps(plan, indent=1), "utf-8")


def _is_exposed_to_git(folder: Path) -> bool:
    """True if Git would track what is written to ``folder``."""
    parent = folder.absolute()
    while not parent.is_dir():
        parent = parent.parent

    def git(*args: str) -> int:
        command = ["git", "-C", str(parent), *args]
        return subprocess.run(command, capture_output=True).returncode

    if git("rev-parse", "--is-inside-work-tree") != 0:
        return False
    return git("check-ignore", "-q", str(folder.absolute() / "probe")) != 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--yes", action="store_true", help="download for real")
    parser.add_argument("--url", default=GDC_URL, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    plan = build_plan(args.url)
    size = sum(file["file_size"] for file in plan["files"]) / 1e9
    print(f"{plan['project']}, {plan['data_release']}")
    print(f"{len(plan['files'])} files, one per patient, {size:.1f} GB, all open access")
    if not args.yes:
        print(f"Nothing downloaded. Add --yes to download to {args.output}")
        return
    if _is_exposed_to_git(args.output):
        parser.error(f"{args.output} is not ignored by Git: patient data could leak")
    download(plan, args.output, args.url)
    print(f"Complete and verified in {args.output}")


if __name__ == "__main__":
    main()
