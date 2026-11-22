"""Create a deterministic curated ZIP after research outputs are frozen."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = ("README.md", "LICENSE", "CITATION.cff", ".zenodo.json", "CHANGELOG.md",
         "RELEASING.md", "pyproject.toml", "requirements.txt", "requirements-reproduce.txt")
TREES = ("src/focused_rr", "data/focused_rr", "figures/focused_rr", "docs")
EXCLUDED = {"__pycache__", ".git", ".venv", ".idea", ".pytest_cache"}
REQUIRED = (
    *FILES,
    "src/focused_rr/__init__.py",
    "src/focused_rr/detectors.py",
    "src/focused_rr/nearaxis.py",
    "tests/focused_validation.py",
    "data/focused_rr/detectors_traces.npz",
    "data/focused_rr/nearaxis_trajectories.csv",
    "data/focused_rr/sign_map_roots.csv",
    "docs/EXTENSION_RELEASE_PROOF.md",
    *(f"scripts/focused_{stem}.py" for stem in ("sign_map", "detectors", "nearaxis")),
    *(f"tests/focused_{stem}_validation.py" for stem in ("sign_map", "detectors", "nearaxis")),
    *(f"docs/referee_checks/{stem}.{suffix}"
      for stem in ("fourier_sign", "detector_phase", "loop_elliptic", "ll_tangent")
      for suffix in ("py", "json")),
)


def members():
    paths = [ROOT / name for name in FILES]
    paths += list((ROOT / "scripts").glob("focused_*.py"))
    paths += list((ROOT / "tests").glob("focused_*.py"))
    for name in TREES:
        folder = ROOT / name
        if folder.exists():
            paths.extend(path for path in folder.rglob("*") if path.is_file())
    paths.append(Path(__file__).resolve())
    return sorted({p for p in paths if p.is_file() and not EXCLUDED.intersection(p.relative_to(ROOT).parts)
                   and p.suffix not in {".pyc", ".pyo", ".nbc", ".nbi"}},
                  key=lambda p: p.relative_to(ROOT).as_posix())


def validate_members(files):
    names = {path.relative_to(ROOT).as_posix() for path in files}
    missing = sorted(set(REQUIRED) - names)
    if missing:
        raise ValueError("Required release files missing: " + ", ".join(missing))
    orbit_records = {path.with_suffix("") for path in files
                     if path.parent == ROOT / "data/focused_rr/nearaxis_orbits"
                     and path.suffix == ".json"}
    orbit_arrays = {path.with_suffix("") for path in files
                    if path.parent == ROOT / "data/focused_rr/nearaxis_orbits"
                    and path.suffix == ".npz"}
    if len(orbit_records) != 18 or orbit_records != orbit_arrays:
        raise ValueError("Expected 18 near-axis orbit records with matching NPZ arrays.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = members()
    try:
        validate_members(files)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output.resolve()
    if output in files:
        parser.error("Output must not overwrite an input file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        archive = zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9)
    except FileExistsError:
        parser.error(f"Output already exists. Choose a new path: {output}")
    manifest = []
    with archive:
        for path in files:
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        info = zipfile.ZipInfo("SHA256SUMS.txt", (1980, 1, 1, 0, 0, 0))
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        archive.writestr(info, "".join(manifest).encode(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(f"Wrote {output} with {len(files)} files and SHA256SUMS.txt")


if __name__ == "__main__":
    main()
