import json
import re
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "supplementary" / "manifest.json"
STATUSES = {"usable", "reference-only", "rejected"}


def _entries():
    return json.loads(MANIFEST.read_text())


def test_manifest_size_and_usable():
    entries = _entries()
    assert len(entries) >= 3
    assert any(e["status"] == "usable" for e in entries)


def test_manifest_entries_valid():
    for e in _entries():
        assert e["urls"] and all(u.startswith("https://") for u in e["urls"])
        assert e["license"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", e["retrieved"])
        assert e["status"] in STATUSES
        assert e["counts_toward_m1"] is False
        lp = e["local_path"]
        assert lp is None or lp.startswith("data/")
        assert lp is None or not lp.startswith("data/raw")
