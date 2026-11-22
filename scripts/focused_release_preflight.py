"""Check release files, metadata and Git status without staging or publishing."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

# Keep the checkout read-only even when importing the builder for the first time.
sys.dont_write_bytecode = True

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        raise SystemExit("Preflight needs Python 3.11+ or tomli installed on Python 3.10.") from None

try:
    import yaml
except ModuleNotFoundError:
    raise SystemExit("Preflight needs PyYAML. Install the project dependencies first.") from None

from build_zenodo_release import ROOT, members, validate_members

MIB = 1024 * 1024


def git(*args, stdin=None, allowed_status=(0,)):
    result = subprocess.run(
        ["git", "--no-optional-locks", *args], cwd=ROOT, input=stdin,
        capture_output=True, check=False,
    )
    if result.returncode not in allowed_status:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def metadata_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8")).get("project")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    versions = {}
    for name, metadata in (("pyproject.toml", project), ("CITATION.cff", citation), (".zenodo.json", zenodo)):
        version = metadata.get("version") if isinstance(metadata, dict) else None
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"{name} requires a non-empty version string.")
        versions[name] = version
    if len(set(versions.values())) != 1:
        raise ValueError("Version mismatch: " + ", ".join(f"{name}={version}" for name, version in versions.items()))

    for name, metadata, fields, authors_key in (
        ("CITATION.cff", citation, ("cff-version", "message", "title"), "authors"),
        (".zenodo.json", zenodo, ("title", "description", "license"), "creators"),
    ):
        for field in fields:
            value = metadata.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} requires a non-empty {field} string.")
        authors = metadata.get(authors_key)
        if not isinstance(authors, list) or not authors:
            raise ValueError(f"{name} requires a non-empty {authors_key} list.")
    if zenodo.get("upload_type") != "software":
        raise ValueError(".zenodo.json must set upload_type to software.")
    return versions["pyproject.toml"]


def main():
    root = Path(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip())).resolve()
    if root != ROOT:
        raise ValueError("Run preflight from the project Git checkout.")

    files = members()
    validate_members(files)
    version = metadata_version()
    print(f"Python {sys.version.split()[0]} | Release {version} | {len(files)} curated files")

    names = [path.relative_to(ROOT).as_posix() for path in files]
    ignored = git("check-ignore", "-z", "--stdin", stdin="\0".join([*names, ""]).encode(), allowed_status=(0, 1))
    if ignored:
        raise ValueError("Curated files ignored by Git: " + ", ".join(os.fsdecode(ignored).split("\0")[:-1]))

    paths = os.fsdecode(git("ls-files", "--cached", "--others", "--exclude-standard", "-z")).split("\0")[:-1]
    sizes = []
    for name in sorted(set(paths)):
        path = ROOT / name
        if path.is_file():
            sizes.append((path.stat().st_size, name))
    largest_size, largest_name = max(sizes)
    print(f"Largest Git-visible file: {largest_name} ({largest_size:,} bytes)")
    for size, name in sizes:
        if size > 50 * MIB:
            print(f"Warning: GitHub warns for files above 50 MiB: {name} ({size / MIB:.1f} MiB)")
    if largest_size > 100 * MIB:
        raise ValueError("GitHub blocks files above 100 MiB in regular Git.")

    print(git("status", "--short", "--branch").decode(errors="replace"), end="")
    print("Preflight passed. Review any Git changes above before publishing.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f"Preflight failed: {exc}") from None
