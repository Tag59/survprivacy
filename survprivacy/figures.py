"""Figures that carry the digest of the result files they were drawn from.

scripts/repo_checks.py uses it to reject a figure that no longer matches its results.
"""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from matplotlib.figure import Figure
from PIL import Image

_KEY = "survprivacy-sources"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_with_sources(figure: Figure, path: Path, sources: Iterable[Path]) -> None:
    """Save a PNG with the name and digest of each source in its metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = json.dumps({source.name: digest(source) for source in sources})
    figure.savefig(path, dpi=160, format="png", metadata={_KEY: stamp})


def read_sources(path: Path) -> dict[str, str]:
    """Return the digests stored in a PNG, or an empty dict if there are none."""
    with Image.open(path) as image:
        return json.loads(image.info.get(_KEY, "{}"))
