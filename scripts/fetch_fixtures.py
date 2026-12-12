"""Fetch local dev/CI fixtures for WAY-147 (tracker/event-engine integration).

Only the TrackID3x3 Outdoor MOT ground-truth text files are downloaded
automatically. They are small, plain text, and covered by the upstream
repository's own license statements (see `docs/DATA_SOURCES.md`).

SportsMOT and MUVY are **not** downloaded by this script:

- SportsMOT requires accepting competition terms on CodaLab and forbids
  redistribution, so it can never be automated or cached in CI.
- MUVY is a single 7.8 GB zip that has to be pulled by hand and pruned down to
  the basketball folders.

Those subcommands print manual instructions plus the license terms and report
whether the expected layout is already present under the fixture root.

Untrusted-data hygiene: this script never executes anything from a downloaded
file. It only writes bytes under the chosen root directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

DEFAULT_ROOT = Path("data/fixtures")
TIMEOUT_S = 60

TRACKID3X3_BASE = (
    "https://raw.githubusercontent.com/open-starlab/TrackID3x3/main/ground_truth/Outdoor/MOT"
)
TRACKID3X3_FILES = [f"IMG_{n:04d}.txt" for n in range(104, 116)]  # IMG_0104.txt .. IMG_0115.txt
TRACKID3X3_SUBDIR = Path("trackid3x3") / "Outdoor" / "MOT"
TRACKID3X3_LICENSE = (
    "CC BY 4.0 (dataset, unless otherwise stated); repository code Apache 2.0. "
    "https://github.com/open-starlab/TrackID3x3"
)

SPORTSMOT_LICENSE = (
    'CC BY-NC 4.0. The upstream README states: "SportsMOT is licensed under a '
    'Creative Commons Attribution-NonCommercial 4.0 International License." and '
    '"You agree not to distribute the SportsMOT dataset without prior written '
    'permission." https://github.com/MCG-NJU/SportsMOT'
)

MUVY_LICENSE = (
    "CC BY 4.0 (Zenodo record 13883315, version 1.0.0, published 2024-10-03). "
    "Source videos are YouTube Creative Commons videos; use and redistribution "
    '"should be interpreted in accordance with the applicable Creative Commons '
    "license terms and YouTube's Terms of Service\". "
    "https://zenodo.org/records/13883315"
)

MUVY_MD5 = "607051346013728c1e14dcdd94f319c1"
MUVY_ZIP = "MUVY_v01.zip"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str) -> bytes:
    """Fetch `url` and return the raw bytes. Raises loudly on any HTTP error."""
    request = urllib.request.Request(url, headers={"User-Agent": "streetball-fixtures/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            data: bytes = response.read()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Network error fetching {url}: {exc.reason}") from exc
    if not data:
        raise SystemExit(f"Empty response body for {url}")
    return data


def fetch_trackid3x3(root: Path, files: list[str]) -> int:
    """Download the TrackID3x3 Outdoor MOT ground-truth files. Returns file count fetched."""
    dest_dir = root / TRACKID3X3_SUBDIR
    dest_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = root / "trackid3x3" / "FETCH.json"
    retrieved = date.today().isoformat()
    entries: dict[str, dict[str, object]] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text())
            if isinstance(existing, dict) and isinstance(existing.get("files"), dict):
                entries = existing["files"]
        except (json.JSONDecodeError, OSError):
            entries = {}

    fetched = 0
    for name in files:
        dest = dest_dir / name
        if dest.exists():
            print(f"skip (present)  {dest}")
            entries.setdefault(
                name,
                {
                    "url": f"{TRACKID3X3_BASE}/{name}",
                    "sha256": sha256_of(dest),
                    "bytes": dest.stat().st_size,
                    "retrieved": retrieved,
                    "license": TRACKID3X3_LICENSE,
                },
            )
            continue
        url = f"{TRACKID3X3_BASE}/{name}"
        data = _download(url)
        dest.write_bytes(data)
        entries[name] = {
            "url": url,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "retrieved": retrieved,
            "license": TRACKID3X3_LICENSE,
        }
        fetched += 1
        print(f"fetched         {dest}  ({len(data)} bytes)")

    manifest = {
        "dataset": "trackid3x3",
        "source": TRACKID3X3_BASE,
        "retrieved": retrieved,
        "license": TRACKID3X3_LICENSE,
        "files": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote           {manifest_path}")
    return fetched


def describe_manual(dataset: str, expected: Path, license_text: str, steps: list[str]) -> int:
    """Print the manual instructions + license, and report whether data is present."""
    print(f"=== {dataset}: manual download only ===")
    print()
    print("License:")
    print(f"  {license_text}")
    print()
    print("Steps:")
    for i, step in enumerate(steps, start=1):
        print(f"  {i}. {step}")
    print()
    print(f"Expected layout under root: {expected}")
    if expected.exists():
        print(f"STATUS: present -> {expected}")
    else:
        print(f"STATUS: absent. Fixture tests for {dataset} will skip.")
    return 0


def sportsmot(root: Path) -> int:
    return describe_manual(
        "sportsmot",
        root / "sportsmot",
        SPORTSMOT_LICENSE,
        [
            "Sign up and accept the competition terms at "
            "https://codalab.lisn.upsaclay.fr/competitions/12424#participate",
            f"Download the basketball split and put it under {root / 'sportsmot'} "
            "(MOT Challenge 17 layout: <seq>/seqinfo.ini + <seq>/gt/gt.txt).",
            "This dataset is NOT redistributable and is NEVER cached or committed. "
            "CI fixture tests for SportsMOT skip.",
        ],
    )


def muvy(root: Path, zip_path: Path | None) -> int:
    rc = describe_manual(
        "muvy",
        root / "muvy",
        MUVY_LICENSE,
        [
            f"Download {MUVY_ZIP} (7.8 GB, md5 {MUVY_MD5}) from "
            "https://zenodo.org/records/13883315",
            f"Verify it: python3 scripts/fetch_fixtures.py muvy --zip /path/to/{MUVY_ZIP}",
            f"Extract ONLY the basketball folders into {root / 'muvy'} "
            "(the zip preview fails with 'Too many files inside the ZIP file', so the "
            "exact basketball folder name is unverified).",
        ],
    )
    if zip_path is None:
        return rc
    if not zip_path.exists():
        print(f"\nERROR: --zip path does not exist: {zip_path}", file=sys.stderr)
        return 2
    actual = md5_of(zip_path)
    print()
    print(f"md5({zip_path}) = {actual}")
    if actual == MUVY_MD5:
        print("STATUS: md5 matches the Zenodo record. Safe to extract.")
        return rc
    print(f"STATUS: md5 MISMATCH (expected {MUVY_MD5}). Do not extract.", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_fixtures.py",
        description=(
            "Fetch local dev/CI fixtures for WAY-147. Only TrackID3x3 Outdoor MOT "
            "ground truth is downloaded automatically (stdlib urllib only)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_track = sub.add_parser("trackid3x3", help="download Outdoor MOT GT files (automatic)")
    p_track.add_argument(
        "--files",
        nargs="+",
        default=TRACKID3X3_FILES,
        metavar="NAME",
        help=f"limit the set of files to fetch (default: all {len(TRACKID3X3_FILES)})",
    )
    p_track.add_argument(
        "--root",
        default=str(DEFAULT_ROOT),
        help=f"fixture root directory (default: {DEFAULT_ROOT})",
    )

    p_sports = sub.add_parser("sportsmot", help="print manual instructions (never automated)")
    p_sports.add_argument("--root", default=str(DEFAULT_ROOT), help="fixture root directory")

    p_muvy = sub.add_parser("muvy", help="print manual instructions and optionally verify a zip")
    p_muvy.add_argument("--root", default=str(DEFAULT_ROOT), help="fixture root directory")
    p_muvy.add_argument(
        "--zip",
        default=None,
        help=f"path to {MUVY_ZIP}; its md5 is checked against the Zenodo record",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root)

    if args.command == "trackid3x3":
        fetch_trackid3x3(root, list(args.files))
        return 0
    if args.command == "sportsmot":
        return sportsmot(root)
    if args.command == "muvy":
        return muvy(root, Path(args.zip) if args.zip else None)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
