# Focused-field radiation reaction · 2.1.0

This software contains numerical research code for classical electron dynamics in focused laser and finite magnetic fields with Landau–Lifshitz radiation reaction. It includes a weak-pulse compensation map, common-plane detector comparisons, and an evaluation of near-axis field truncations against the exact circular loop.

The repository retains the older `src/mre_rr` and `scripts/block*.py` as **historical, unsupported source**; they are excluded from the curated archive. The earlier reduced-model claims are not supported by this release and are omitted from the revised manuscript. In the repository the old all-figure runner requires `--legacy-unvalidated`.

## Install

Python 3.10 or newer. From this directory:

```sh
python -m pip install -e .
# For practical scan performance, install the optional acceleration dependency:
python -m pip install -e ".[focused]"
```

The installed package is `focused_rr`; Numba is optional for import, but is recommended for full scans. NumPy, SciPy and Matplotlib are required; PyYAML is used by the release preflight and legacy scripts.

For the top-level dependency versions recorded with Python 3.14.3 on Windows, use `python -m pip install -r requirements-reproduce.txt`, then `python -m pip install -e ".[focused]" --no-deps`. This records the tested direct dependencies, not a complete transitive lock file. The [PyCharm and Zenodo guide (Russian)](docs/PYCHARM_ZENODO_RU.md) explains interpreter setup, updating the existing repository, reserving a DOI, and publishing a verified archive.

## Reproduce

Run from the extracted archive root. The tests and figure commands below may overwrite files in the extraction. Keep the ZIP as a reference for the frozen outputs.

### Extension validation and figures

```sh
python tests/focused_sign_map_validation.py -v
python tests/focused_detectors_validation.py
python tests/focused_nearaxis_validation.py
python scripts/focused_sign_map.py figure
python scripts/focused_detectors.py --analysis-only
python scripts/focused_nearaxis.py --collect
```

The figure and analysis commands read the archived data. The detector and near-axis tests integrate selected reference orbits. Use the `focused` extra for these checks when practical. See [extension reproduction](docs/EXTENSIONS.md) for data formats, run times, independent calculations and optional full recomputation.

### Baseline validation and figures

```sh
python tests/focused_validation.py
python tests/focused_reviewer_field_checks.py
python scripts/focused_scan.py --analysis-only
```

The original production scans are computationally intensive. The pilot uses four workers, and both scan commands accept `--workers`.

```sh
python scripts/focused_pilot.py
python scripts/focused_scan.py --workers 4
python scripts/focused_robustness.py --workers 4
python scripts/focused_weak_limit.py
python scripts/focused_feedback_reversal.py
```

The feedback-reversal script writes `data/focused_rr/feedback_reversal.json`. The scan includes production, convergence and trace calculations and renders figures and `summary.json`. The robustness command produces both supplementary suites. To render the existing production data without rerunning trajectories use `python scripts/focused_scan.py --analysis-only`; `--traces-only` recomputes traces and renders. The independent reviewer check writes `tests/reviewer_field_checks.json`; its archived reference is [docs/reviewer_field_checks.json](docs/reviewer_field_checks.json). Figures can differ in metadata or rendering across software versions; compare numerical quantities with suitable tolerances rather than expecting byte identity from reruns.

The frozen production grid contains 241 paired case records representing 228 unique effective configurations; 13 records are shared controls, not independent samples. Other checks are described in [data/focused_rr/README.md](data/focused_rr/README.md) and [docs/NUMERICAL_AUDIT.md](docs/NUMERICAL_AUDIT.md). The data represent finite-time observables or specified detector crossings; they do not by themselves establish universal asymptotic behavior. Numerical closure checks and independent analytic comparisons have different roles. The external-field model does not include a physical magnet driver or plasma feedback.

The recorded calculation environment was Windows 11, Intel i7-13620H (10 cores/16 threads), Python 3.14.3, NumPy 2.4.2, SciPy 1.18.1, Matplotlib 3.11.1 and Numba 0.64.0. The code has a pure-Python fallback when Numba is unavailable, but full scans can then be impractically slow. Different hardware and package versions may alter run time and floating-point details.

## Citation and license

Zenodo has reserved DOI `10.5281/zenodo.24439361` for software version 2.1.0. Public deposit is pending. [Reserved DOI](https://doi.org/10.5281/zenodo.24439361)

Software citation metadata and the MIT license are provided in [CITATION.cff](CITATION.cff) and [LICENSE](LICENSE). The 22 November 2026 author revision updates S. N. Andreev's affiliation in both CFF and Zenodo metadata. [Author revision and release status](docs/AUTHOR_REVISION_RELEASE.md)

The [Zenodo metadata checklist (Russian)](docs/ZENODO_METADATA_RU.md) provides the current description, creator details, funding acknowledgment and related-work settings for manual transfer to the deposit form. The metadata audit aligns keywords with the focused-field model and replaces the earlier draft description.

The archive preparation steps and changes since the frozen 2.1.0rc1 candidate are documented in [RELEASING.md](RELEASING.md) and [CHANGELOG.md](CHANGELOG.md). The [2.1.0rc1 verification report](docs/EXTENSION_RELEASE_PROOF.md) records the checks for that candidate. [Source repository](https://github.com/NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics)

## Acknowledgments

This work was partially supported by the State Assignment of the Ministry of Science and Higher Education of the Russian Federation (Project No. FZEN-2023-0006), the Nantong Science and Technology Plan Project (Grant Nos. JC2020137 and JC2020138), the Key Research and Development Program of Jiangsu Province of China (Grant No. BE2021013-1), the Natural Science Foundation of Jiangsu Province (Grant No. BK20201438), and in part by the Natural Science Research Project of Jiangsu Provincial Institutions of Higher Education (Grant Nos. 20KJA510002 and 20KJB510010).

## Author contributions

| Author | CRediT roles |
| --- | --- |
| Nikolai S. Akintsov | Conceptualization, Methodology, Formal analysis, Writing – original draft, Supervision |
| Artem P. Nevecheria | Methodology, Software, Validation, Formal analysis, Visualization, Writing – review & editing |
| Stepan N. Andreev | Investigation, Writing – review & editing |
| Qing-Hua Qin | Resources, Writing – review & editing |

The authors declare no conflicts of interest.
