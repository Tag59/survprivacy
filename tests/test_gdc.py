import json
import subprocess

import pytest
from fake_gdc import FakeGDC, fake_id, serve

from survprivacy.data.gdc import DownloadError, build_plan, download, main


@pytest.fixture
def gdc():
    return FakeGDC()


@pytest.fixture
def url(gdc):
    with serve(gdc) as address:
        yield address


def test_query_asks_for_open_access_primary_tumour_expression(gdc, url):
    gdc.add_patients(1)
    build_plan(url)
    asked = json.dumps(dict(gdc.queries)["files"])
    for value in ("TCGA-BRCA", "open", "Primary Tumor", "STAR - Counts"):
        assert value in asked


def test_no_barcode_is_requested(gdc, url, tmp_path):
    gdc.add_patients(1)
    download(build_plan(url), tmp_path, url, wait=0)
    assert {endpoint for endpoint, _ in gdc.queries} == {"files", "cases"}
    assert "submitter_id" not in json.dumps(gdc.queries)


def test_controlled_access_file_stops_everything(gdc, url):
    gdc.add_case("p")
    gdc.add_file("p", [1, 2, 3, 4], access="controlled")
    with pytest.raises(PermissionError, match="open access"):
        build_plan(url)


def test_one_file_per_patient_preferring_frozen_tissue(gdc, url):
    gdc.add_case("p")
    gdc.add_file("p", [1, 2, 3, 4], tag="a", ffpe=True)
    frozen = gdc.add_file("p", [1, 2, 3, 4], tag="b")
    gdc.add_file("p", [1, 2, 3, 4], tag="c", ffpe=True)
    assert [f["file_id"] for f in build_plan(url)["files"]] == [frozen]


def test_truncated_answer_is_rejected(gdc, url):
    gdc.add_patients(3)
    with pytest.raises(DownloadError, match="3"):
        build_plan(url, page_size=2)


def test_unexpected_identifier_never_becomes_a_path(gdc, url):
    gdc.add_case("p")
    gdc.add_file("p", [1, 2, 3, 4])
    gdc.files[0]["file_id"] = "../../evil"
    with pytest.raises(DownloadError, match="identifier"):
        build_plan(url)


def test_download_stores_verified_files_and_provenance(gdc, url, tmp_path):
    gdc.add_patients(5)
    download(build_plan(url), tmp_path, url, wait=0)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["data_release"] == "Fake Release 1"
    assert len(manifest["files"]) == 5
    for file in manifest["files"]:
        stored = tmp_path / "expression" / f"{file['file_id']}.tsv"
        assert stored.read_bytes() == gdc.content[file["file_id"]]
    assert len(json.loads((tmp_path / "cases.json").read_text())) == 5


def test_second_run_downloads_nothing(gdc, url, tmp_path):
    gdc.add_patients(3)
    download(build_plan(url), tmp_path, url, wait=0)
    gdc.downloads.clear()
    download(build_plan(url), tmp_path, url, wait=0)
    assert gdc.downloads == []


def test_interrupted_or_damaged_file_is_fetched_again(gdc, url, tmp_path):
    gdc.add_patients(3)
    download(build_plan(url), tmp_path, url, wait=0)
    damaged = gdc.files[1]["file_id"]
    (tmp_path / "expression" / f"{damaged}.tsv").write_bytes(b"half a fi")
    gdc.downloads.clear()
    download(build_plan(url), tmp_path, url, wait=0)
    assert gdc.downloads == [damaged]


def test_temporary_server_error_is_retried(gdc, url, tmp_path):
    gdc.add_patients(1)
    gdc.failures[gdc.files[0]["file_id"]] = 2
    download(build_plan(url), tmp_path, url, wait=0)
    assert len(gdc.downloads) == 3


def test_wrong_checksum_is_never_kept(gdc, url, tmp_path):
    gdc.add_patients(2)
    bad = gdc.files[0]["file_id"]
    gdc.corrupt.add(bad)
    with pytest.raises(DownloadError, match="checksum"):
        download(build_plan(url), tmp_path, url, wait=0)
    assert not (tmp_path / "expression" / f"{bad}.tsv").exists()
    assert not (tmp_path / "manifest.json").exists()


def test_command_line_only_shows_the_plan_without_yes(gdc, url, tmp_path, capsys):
    gdc.add_patients(2)
    main(["--output", str(tmp_path / "d"), "--url", url])
    shown = capsys.readouterr().out
    assert "2 files" in shown
    assert fake_id("p0") not in shown
    assert gdc.downloads == []
    assert not (tmp_path / "d").exists()


def test_command_line_refuses_a_folder_git_would_track(gdc, url, tmp_path):
    gdc.add_patients(1)
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path / "d"), "--url", url, "--yes"])
    (tmp_path / ".gitignore").write_text("/d/\n")
    main(["--output", str(tmp_path / "d"), "--url", url, "--yes"])
    assert (tmp_path / "d" / "manifest.json").exists()


def test_primary_disease_flag_is_requested(gdc, url, tmp_path):
    gdc.add_patients(1)
    download(build_plan(url), tmp_path, url, wait=0)
    assert "diagnosis_is_primary_disease" in dict(gdc.queries)["cases"]["fields"]
