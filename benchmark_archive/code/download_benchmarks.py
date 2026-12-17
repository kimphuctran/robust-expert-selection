#!/usr/bin/env python3
"""Download and verify the two public natural-shift benchmark releases.

Uses only Python's standard library. Downloads are pinned by URL, byte size,
and SHA-256. Extraction copies explicitly named regular files; it never calls
extractall and rejects traversal paths, archive symlinks, and unsafe targets.

Examples (from the manuscript directory):
    python code/download_benchmarks.py
    python code/download_benchmarks.py --datasets gas --data-root data/benchmarks
    python code/download_benchmarks.py --verify-only --data-root /path/to/data

The existing extracted data must have the same layout produced by this script.
The source archive can be supplied in --archive-dir to reproduce offline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tarfile
import tempfile
import urllib.request
import zipfile


CHUNK = 1024 * 1024
GAS_HASHES = {
    1: "f346beee8e0c5e31ac5961845b6d96a70dc1ccf799481592fb2f0d96a81952e6",
    2: "07f7e94a9bf4377240f9b230d20c750932fc785d4766b6a4b7fc370a035c825a",
    3: "a4c7a1a6744df32f0ca139c75c3b4dade7cc99f57a7785d28cb0f62577dd2061",
    4: "bd76f86be34ffe89f46a27c6fc2b5b8c6ebfcf984dff4b3e5befc76d98034b7f",
    5: "3f95cb6e4a39a94bbacd2f1984f1754c9fb5eb3221812975ad70edbcea7abaec",
    6: "83348c504105a5aa5264d1209f2a5d7ba7d9c8bcae60290395f201ac4708ff95",
    7: "3168cb56d5c9bc29c36184e2e73c9f3474adb3c4a893b1ce0d88b6c47698cfdb",
    8: "296346b932893ea18c513e23ac5b660f35e1c499fde8254d4804a2ce8a1b4ca7",
    9: "e019f11f4fa8336ab1f41f7503eb456b3679da0a84eb8032fe6cef90f0547826",
    10: "30011067c7c05c2b01038f84c73af0c6f1820b622fa2b0ad89111cb4c649f791",
}

SPECS = {
    "gas": {
        "archive": "gas_sensor_drift_uci224.zip",
        "url": "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip",
        "bytes": 9_989_262,
        "sha256": "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4",
        "subdirectory": "gas_sensor_drift_uci224",
        "members": {
            f"Dataset/batch{i}.dat": h for i, h in GAS_HASHES.items()
        },
    },
    "civilcomments": {
        "archive": "civilcomments_v1.0.tar.gz",
        "url": "https://huggingface.co/datasets/pangwei/wilds-civilcomments/resolve/9f6125cf264d61ea1ea19937f430900077b6bdfb/civilcomments_v1.0.tar.gz",
        "bytes": 90_910_086,
        "sha256": "cfc65ff0cfc9e91f9afd2856d2212076ebb94deebfb6c5a1b2a32ccd97149b5f",
        "subdirectory": "civilcomments_v1.0",
        "members": {
            "all_data_with_identities.csv": "5fbf41b9903e6a8f78a3c2e5ea3a659621336538a48c1be8d051d50082b5af79",
            "RELEASE_v1.0.txt": "c188b849047a822e4568cfeb8fee497383dd9225dd51fd1fea38286f4700295a",
        },
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(path: Path, digest: str, size: int | None = None) -> bool:
    return (
        path.is_file()
        and (size is None or path.stat().st_size == size)
        and sha256_file(path) == digest
    )


def member_name(raw: str) -> str:
    """Canonical archive path, rejecting all absolute or traversal paths."""
    path = PurePosixPath(raw)
    if "\\" in raw or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive member name: {raw!r}")
    # Colon-bearing names can represent drive paths on Windows.
    if any(":" in part for part in path.parts):
        raise ValueError(f"Unsafe archive member name: {raw!r}")
    return path.as_posix()


def target_path(root: Path, name: str) -> Path:
    target = root.joinpath(*PurePosixPath(member_name(name)).parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Extraction target leaves data directory: {name!r}")
    return target


def download(spec: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / spec["archive"]
    if path.exists():
        if not verified(path, spec["sha256"], spec["bytes"]):
            raise ValueError(
                f"Existing archive failed verification: {path}. "
                "Remove or relocate it before retrying."
            )
        print(f"Verified existing archive: {path}", flush=True)
        return path
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".part", dir=directory
    )
    temporary = Path(temporary_name)
    try:
        digest = hashlib.sha256()
        size = 0
        request = urllib.request.Request(
            spec["url"], headers={"User-Agent": "TRIT-reproducibility/1.0"}
        )
        with os.fdopen(descriptor, "wb") as output:
            with urllib.request.urlopen(request, timeout=30) as response:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    size += len(block)
                    if size > spec["bytes"]:
                        raise ValueError("Download exceeds the pinned archive size")
                    output.write(block)
                    digest.update(block)
        if size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
            raise ValueError("Downloaded archive size or SHA-256 does not match")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Downloaded and verified: {path} ({spec['bytes']:,} bytes)", flush=True)
    return path


def copy_member(source, target: Path, expected_hash: str) -> None:
    if verified(target, expected_hash):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".part", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            shutil.copyfileobj(source, output, CHUNK)
        if sha256_file(temporary) != expected_hash:
            raise ValueError(f"Extracted member checksum mismatch: {target.name}")
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def extract_verified(archive: Path, spec: dict, root: Path) -> None:
    """Copy only expected regular members after validating the whole archive."""
    if not verified(archive, spec["sha256"], spec["bytes"]):
        raise ValueError("Archive verification is required before extraction")
    root.mkdir(parents=True, exist_ok=True)
    expected = spec["members"]
    members = {}
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                name = member_name(item.filename)
                mode = item.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise ValueError(f"Archive symlink is not permitted: {name}")
                if item.is_dir():
                    continue
                if name not in expected or name in members:
                    raise ValueError(f"Unexpected or repeated member: {name}")
                members[name] = item
            if set(members) != set(expected):
                raise ValueError("Archive is missing expected benchmark files")
            for name, item in members.items():
                with bundle.open(item) as stream:
                    copy_member(stream, target_path(root, name), expected[name])
    else:
        with tarfile.open(archive, "r:gz") as bundle:
            for item in bundle.getmembers():
                name = member_name(item.name)
                if item.isdir():
                    continue
                if not item.isfile():
                    raise ValueError(f"Non-regular archive member: {name}")
                if name not in expected or name in members:
                    raise ValueError(f"Unexpected or repeated member: {name}")
                members[name] = item
            if set(members) != set(expected):
                raise ValueError("Archive is missing expected benchmark files")
            for name, item in members.items():
                with bundle.extractfile(item) as stream:
                    copy_member(stream, target_path(root, name), expected[name])


def verify_extracted(spec: dict, root: Path) -> dict:
    files = {}
    for name, digest in spec["members"].items():
        path = target_path(root, name)
        if not verified(path, digest):
            raise ValueError(f"Missing file or extracted checksum mismatch: {path}")
        files[name] = {"bytes": path.stat().st_size, "sha256": digest}
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", choices=tuple(SPECS), nargs="+", default=list(SPECS)
    )
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "benchmarks",
    )
    parser.add_argument(
        "--archive-dir", type=Path,
        help="Directory containing verified source archives; defaults to DATA_ROOT/archives",
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="Verify extracted files without downloading or changing anything",
    )
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    archives = (args.archive_dir or data_root / "archives").expanduser().resolve()
    for dataset in dict.fromkeys(args.datasets):
        spec = SPECS[dataset]
        root = target_path(data_root, spec["subdirectory"])
        if not args.verify_only:
            archive = download(spec, archives)
            extract_verified(archive, spec, root)
        files = verify_extracted(spec, root)
        print(json.dumps({"dataset": dataset, "directory": str(root), "verified_files": len(files)}))


if __name__ == "__main__":
    main()
