# Preparing a release archive

For the full Windows workflow, see [Updating GitHub through PyCharm and publishing in Zenodo (Russian)](docs/PYCHARM_ZENODO_RU.md). It covers the existing remote, a new Python environment, unversioned research files, metadata, DOI reservation, validation, commits, tags, and release publication.

Use the [field-by-field metadata checklist and copy-ready descriptions](docs/ZENODO_METADATA_RU.md) to update the existing Zenodo draft. The third local prepublication build contains this metadata audit; the second build remains a preserved earlier snapshot.

The 22 November 2026 author revision prepares software version `2.1.0` for manual deposit under the reserved DOI `10.5281/zenodo.24439361`. Use the existing Zenodo draft and update S. N. Andreev's affiliation in its creator form from `.zenodo.json`. The local prepublication ZIP is built from the working tree before the release commit. Public deposit and DOI registration are pending. [Author revision and release status](docs/AUTHOR_REVISION_RELEASE.md)

## Recommended publication sequence

1. Review scientific content, creator details, license and release status. Keep the versions in `pyproject.toml`, `.zenodo.json`, and `CITATION.cff` aligned.
2. Use the existing Zenodo draft with reserved DOI `10.5281/zenodo.24439361`. Compare the form with the current metadata, including the funding paragraph in the description. Keep automatic GitHub archival for this repository disabled when using this manual workflow.
3. Run `python scripts/focused_release_preflight.py` from the Git checkout. This requires Python 3.11+ (or `tomli` on Python 3.10), PyYAML and Git. It checks key metadata and required files, but does not validate the full CFF schema or require a clean tree.
4. Include all intended files in the release commit and resolve any remote changes. Check that `git status --short` is empty before the publication build, since the builder reads working files.
5. Build into a new output path:

   ```sh
   python scripts/build_zenodo_release.py --output dist/focused-rr-2.1.0.zip
   ```

6. Compare the SHA-256 of the new ZIP with the recorded SHA-256 of the locally verified ZIP. A match carries over the archive checks. If the ZIP differs, verify its manifest and compare the scientific payload before deciding which checks to repeat. Run Git preflight in the checkout and keep a separate extraction for numerical validation, which may update extracted reports. [Detailed verification commands](docs/PYCHARM_ZENODO_RU.md)
7. Push the verified commit and its version tag. If resolving a rejected push changes the release commit, rebuild and verify before tagging.
8. Upload the verified ZIP to the reserved Zenodo draft, review metadata, and publish. Download it again and compare SHA-256. Cite the actual version DOI.
9. Create a GitHub Release from the same tag, attach the same curated ZIP, and link the published Zenodo record.

The builder refuses to overwrite an existing output. A new local verification attempt may use a new directory. Use a new Zenodo version for substantial changes to published contents; minor corrections may qualify for Zenodo's time-limited [published-file editing workflow](https://help.zenodo.org/docs/deposit/manage-files/#modify-files-after-publication). Metadata-only changes to the web record do not update the archived ZIP. Do not rename the old candidate ZIP to impersonate a newer version.

## Archive contents and evidence

The builder packages focused source, scripts, tests, data, figures, metadata and documentation. It includes the nested near-axis orbit records and their NPZ arrays, detector traces, independent checks, and `requirements-reproduce.txt`. The SHA-256 manifest covers every payload file; ZIP members use sorted names and fixed timestamps. The current preflight and publication guide are also included. Git-only settings such as `.gitattributes` remain in the repository.

Historical `mre_rr` source, old block scripts, the Git directory, environments and manuscript files are excluded from this curated software ZIP. GitHub's automatic repository archives have a different scope. The [earlier verification report](docs/EXTENSION_RELEASE_PROOF.md) applies to the frozen `2.1.0rc1` artifact, not automatically to a subsequently changed archive.

The updated manuscript and supplementary material are prepared in `revision_package/pop_author_revision_2026-11-22/`, outside this Git repository. Check the availability statement against the live record after publication and rebuild the manuscript package if its text needs updating. Preserve the frozen `focused-rr-2.1.0rc1.zip` and `pop_extended_2026-11-21.zip` as dated records.

For manual software deposits, use a single source ZIP with resource type Software, and check the form against `.zenodo.json`. See [Zenodo manual software uploads](https://help.zenodo.org/docs/github/archive-software/manual-upload/), [version management](https://help.zenodo.org/docs/deposit/manage-versions/), and [DOI reservation](https://help.zenodo.org/docs/deposit/describe-records/reserve-doi/). The optional GitHub integration archives a repository snapshot and uses `.zenodo.json` in preference to CFF when both exist; see [software metadata](https://help.zenodo.org/docs/github/describe-software/). Choose either manual or automatic deposition for a release to avoid duplicate records.
