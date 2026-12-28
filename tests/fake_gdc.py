"""A local stand-in for the GDC API, serving invented patients in the real formats."""

import hashlib
import json
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import numpy as np

GENES = [
    ("ENSG00000000001.1", "AAA", "protein_coding"),
    ("ENSG00000000002.1", "BBB", "protein_coding"),
    ("ENSG00000000003.1", "CCC", "lncRNA"),
    ("ENSG00000000004.1_PAR_Y", "AAA", "protein_coding"),
]


def fake_id(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))


def expression_file(tpm: list[float]) -> bytes:
    lines = [
        "# gene-model: GENCODE v36",
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second"
        "\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded",
    ]
    lines += [
        f"{name}\t\t\t100\t100\t100\t\t\t"
        for name in ("N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous")
    ]
    lines += [
        f"{gene}\t{symbol}\t{kind}\t5\t2\t3\t{value}\t1.0\t1.0"
        for (gene, symbol, kind), value in zip(GENES, tpm, strict=True)
    ]
    return ("\n".join(lines) + "\n").encode()


class FakeGDC:
    """Holds the invented cases and files, and records what was asked."""

    def __init__(self) -> None:
        self.cases, self.files, self.content = [], [], {}
        self.downloads, self.queries = [], []
        self.failures = {}  # file id -> how many times to answer 500
        self.corrupt = set()  # file ids whose content is altered in transit

    def add_case(
        self,
        name,
        *,
        dead=False,
        days=1000,
        age=60,
        stage="Stage IIA",
        race="white",
        other_diagnoses=(),
    ):
        case_id = fake_id(name)
        self.cases.append(
            {
                "id": case_id,
                "case_id": case_id,
                "demographic": {
                    "vital_status": "Dead" if dead else "Alive",
                    "days_to_death": days if dead else None,
                    "age_at_index": age,
                    "race": race,
                    "gender": "female",
                },
                "diagnoses": [
                    *other_diagnoses,
                    {
                        "ajcc_pathologic_stage": stage,
                        "diagnosis_is_primary_disease": True,
                    },
                ],
                "follow_ups": []
                if dead or days is None
                else [{"days_to_follow_up": days // 2}, {"days_to_follow_up": days}],
            }
        )
        return case_id

    def add_file(self, case_name, tpm, *, sample="Primary Tumor", tag="", ffpe=False,
                 access="open"):  # fmt: skip
        file_id = fake_id(f"file-{case_name}-{sample}-{tag}")
        body = expression_file(tpm)
        self.content[file_id] = body
        self.files.append(
            {
                "id": file_id,
                "file_id": file_id,
                "access": access,
                "md5sum": hashlib.md5(body).hexdigest(),
                "file_size": len(body),
                "cases": [
                    {
                        "case_id": fake_id(case_name),
                        "samples": [
                            {
                                "sample_type": sample,
                                "preservation_method": "FFPE" if ffpe else "OCT",
                            }
                        ],
                    }
                ],
            }
        )
        return file_id

    def add_patients(self, n, seed=0):
        rng = np.random.default_rng(seed)
        for i in range(n):
            days = int(rng.integers(30, 4000))
            self.add_case(f"p{i}", dead=bool(i % 3 == 0), days=days, age=40 + i % 40)
            self.add_file(f"p{i}", rng.gamma(2, 5, 4).round(3).tolist())


@contextmanager
def serve(gdc: FakeGDC):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/status":
                return self._reply(200, b'{"data_release": "Fake Release 1"}')
            file_id = self.path.removeprefix("/data/")
            gdc.downloads.append(file_id)
            if gdc.failures.get(file_id, 0) > 0:
                gdc.failures[file_id] -= 1
                return self._reply(500, b"try again")
            body = gdc.content[file_id]
            return self._reply(
                200, body[:-5] + b"XXXXX" if file_id in gdc.corrupt else body
            )

        def do_POST(self):
            query = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            endpoint = self.path.strip("/")
            gdc.queries.append((endpoint, query))
            hits = getattr(gdc, endpoint)
            page = {"pagination": {"total": len(hits)}, "hits": hits[: query["size"]]}
            self._reply(200, json.dumps({"data": page}).encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
