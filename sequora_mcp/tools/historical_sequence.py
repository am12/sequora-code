"""Validate an explicitly pinned historical MMseqs database before exposing hits."""
from datetime import date
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path


def validate_sequence_database(cutoff):
    value = os.environ.get("MMSEQS_DB")
    if not value:
        raise ValueError("MMSEQS_DB must explicitly pin a historical sequence database")
    database = Path(value).resolve()
    manifest_path = Path(str(database) + ".manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest["schema_version"] != 1 or manifest["kind"] != "historical_sequence_database":
            raise ValueError("wrong sequence manifest schema/kind")
        if date.fromisoformat(manifest["release_date"]) > date.fromisoformat(cutoff):
            raise ValueError("sequence release is later than cutoff")
        if not isinstance(manifest["source_url"], str) or not manifest["source_url"].startswith("https://"):
            raise ValueError("upstream HTTPS source URL required")
        files = manifest["files"]
        required = {database.name + ending for ending in
                    ("", ".dbtype", ".index", "_h", "_h.dbtype", "_h.index")}
        if not required <= files.keys():
            raise ValueError("sequence manifest omits required database components")
        # Optional indexes and split database files must also be covered. Ignore
        # neighboring releases whose names merely share this database prefix.
        for path in database.parent.glob(database.name + "*"):
            suffix = path.name[len(database.name):]
            if path.is_file() and path != manifest_path and (not suffix or suffix.startswith((".", "_h"))):
                if path.name not in files:
                    raise ValueError(f"unhashed sequence database component: {path.name}")
        signatures = []
        for filename, expected in sorted(files.items()):
            if Path(filename).name != filename:
                raise ValueError("database manifest must use local filenames")
            path = database.parent / filename
            stat = path.stat()
            signatures.append((str(path), expected, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        _check_hashes(tuple(signatures))
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Historical sequence database unavailable: {exc}") from exc
    return database


@lru_cache(maxsize=2)
def _check_hashes(signatures):
    for filename, expected, *_ in signatures:
        digest = hashlib.sha256()
        with Path(filename).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Sequence database SHA256 mismatch: {filename}")
