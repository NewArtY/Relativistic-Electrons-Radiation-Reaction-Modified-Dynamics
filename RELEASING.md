# Releasing and archiving on Zenodo

This repository is archived on [Zenodo](https://zenodo.org) through the GitHub
integration, so that every tagged release receives a citable DOI.

## Files that carry the deposit metadata

| File | Role |
|---|---|
| [`.zenodo.json`](.zenodo.json) | Metadata Zenodo reads when it ingests a GitHub release: title, authors with ORCIDs and affiliations, description, keywords, `"license": "mit"`. It **overrides** whatever Zenodo would infer from the repository. |
| [`CITATION.cff`](CITATION.cff) | Machine-readable citation (GitHub renders a "Cite this repository" button). `preferred-citation` points at the journal article, so `Cite → APA/BibTeX` yields the paper, not just the code. |
| [`LICENSE`](LICENSE) | MIT, matching `license` in `.zenodo.json`, `CITATION.cff` and `pyproject.toml`. |
| [`CHANGELOG.md`](CHANGELOG.md) | Source text for the GitHub release notes, which Zenodo shows on the record page. |

Keep the version string in sync across `pyproject.toml`, `.zenodo.json`,
`CITATION.cff` and the git tag.

## One-time setup

1. Sign in to <https://zenodo.org> with the GitHub account that owns the
   repository (*Log in → GitHub*) and grant the requested permissions.
2. Go to <https://zenodo.org/account/settings/github/> and flip the switch for
   `NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics` to
   **ON**. Only releases created *after* the switch is on are archived.
3. Optional but recommended: link your ORCID under
   *Zenodo → Account → Linked accounts* so the deposit is attributed to it.

## Cutting release v1.0.0

```bash
git add .zenodo.json CITATION.cff CHANGELOG.md RELEASING.md README.md
git commit -m "Add Zenodo deposit metadata and citation files for v1.0.0"
git push origin master

git tag -a v1.0.0 -m "v1.0.0 — code accompanying the Physics of Plasmas submission"
git push origin v1.0.0
```

Then on GitHub: *Releases → Draft a new release → choose tag `v1.0.0` →
title `v1.0.0` → paste the `CHANGELOG.md` entry → Publish release*.

Zenodo picks the release up within a minute or two and mints **two** DOIs:

* a **concept DOI**, which always resolves to the newest version — this is the
  one to cite in the paper and to put in the README badge;
* a **version DOI**, specific to `v1.0.0`.

## After the DOI exists

1. Replace `XXXXXXX` in the README badge and in the "Citing this code" block
   with the concept-DOI number.
2. Uncomment the `doi:` line in `CITATION.cff` and paste the concept DOI.
3. Commit those edits (no new tag needed; the badge points at the concept DOI,
   which stays valid for every later version).
4. Add the DOI to the manuscript's data-availability statement, e.g.

   > The code that supports the findings of this study is openly available in
   > Zenodo at https://doi.org/10.5281/zenodo.XXXXXXX, Ref. NN.

5. On the Zenodo record, *Edit → Related identifiers*, add the article DOI with
   relation **"is supplement to"** once the paper is published, and add the
   journal reference under *Related works*. Zenodo also lets you set the
   *Publisher* and *Journal* fields at that point.

## What ends up in the archive

Zenodo stores the source tarball of the tag, i.e. exactly the git-tracked files.
Generated outputs (`figures/*.pdf`, `figures/*.png`, `data/*.csv`, `tmp/`) are
git-ignored and therefore **not** in the deposit — they are reproduced
deterministically by `python scripts/make_all_figures.py` from `params.yaml`.
If a self-contained archive including the figures and CSV data is preferred,
upload them as an extra file on the Zenodo record after the release, or drop the
corresponding lines from `.gitignore` before tagging.

## Subsequent versions

Bump the version in `pyproject.toml`, `.zenodo.json` (`version`,
`publication_date`) and `CITATION.cff` (`version`, `date-released`), add a
`CHANGELOG.md` entry, tag `vX.Y.Z`, and publish a GitHub release. Zenodo adds it
to the same concept DOI automatically.
