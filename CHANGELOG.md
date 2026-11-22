# Changelog

## 2.1.0 — local release preparation

- Recheck all active metadata; align keywords, expand the Zenodo description to match the current manuscript and archived contents, and provide ready-to-paste descriptions and precise related-work guidance. Preserve the version and reserved DOI; no numerical payload changes accompany this metadata update.
- Align the version metadata and record the depositor-provided reserved DOI `10.5281/zenodo.24439361`.
- Update S. N. Andreev's affiliation in CFF and Zenodo metadata following the 22 November 2026 author revision.
- Record the authors' funding acknowledgment in README and the Zenodo description. Record author contributions and the conflict-of-interest declaration in README.
- Retain the focused-field scientific results from the frozen 2.1.0rc1 candidate, including the weak-pulse compensation map, common-plane detector comparisons and near-axis field evaluation.
- Move the inset and legend of the head-on budget figure, panel (a), to clear the plotted curves. Regenerate the figure from the existing scan and trajectory data.
- Add a Russian guide for updating the existing repository through PyCharm and depositing a curated software archive in Zenodo.
- Record the tested direct dependency versions for Python 3.14.3 and describe creating a separate working environment.
- Add a read-only preflight for metadata consistency, required archive members, Git exclusions and file sizes; it reports but does not reject uncommitted changes.
- Preserve research output bytes across Git checkouts and ignore the generated duplicate reviewer report in `tests`.
- Refuse to overwrite existing release archives and reuse required-member validation in the archive builder and preflight.
- Preserve the frozen `2.1.0rc1` archive and document local verification of the new ZIP and the remaining manual deposit steps.

## 2.1.0rc1 — local release candidate

- Add the weak-pulse compensation map, large-waist scaling checks, and selected full Landau–Lifshitz trajectory pairs.
- Add oriented first-crossing comparisons on common longitudinal planes, with event validation and archived endpoint and trace data.
- Add matched near-axis field truncations, field and orbit comparisons with the exact circular loop, and archived trajectory arrays.
- Package independent calculations and commands for rebuilding the extension figures and validating the frozen data in a relocated extraction.

## 2.0.0rc1 — local release candidate

- Package the `focused_rr` research code and its focused-field workflows.
- Retain the earlier `mre_rr` source in repository history as unsupported historical material; earlier reduced-model conclusions are not supported by this release and are omitted from the revised manuscript.
- Replace unsupported release and DOI claims with candidate metadata. Publication and deposit have not been asserted.
- Add a reproducible, curated archive builder for use after the scientific results are frozen.

## 1.0.0 — historical metadata

Earlier repository metadata described a 1.0.0 release and reduced-model results. Its publication and deposit status have not been verified. Those results are not carried forward as validated findings; consult the repository history for the original record.
