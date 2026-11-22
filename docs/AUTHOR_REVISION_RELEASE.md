# Software release after the 22 November 2026 author revision

The release metadata identifies software version `2.1.0` and reserved Zenodo DOI `10.5281/zenodo.24439361`. The local ZIP is a prepublication build from the working tree. The release commit, tag and public deposit are pending at this stage.

The software citation and Zenodo metadata now list the following affiliation for S. N. Andreev.

> Department of Radiophotonics, Research Center for Telecommunications, Moscow Institute of Physics and Technology (MIPT), Dolgoprudny 141701, Russia

Apply the same affiliation in the **Creators** section of the existing Zenodo draft before publication. The form should list version `2.1.0` and the title **Focused laser and finite magnetic-field electron dynamics with radiation reaction**. Copy the funding acknowledgment from the Zenodo description metadata into the form. [Software citation metadata](../CITATION.cff) · [Zenodo metadata](../.zenodo.json)

The first local prepublication build preserved the scientific payload of the frozen `2.1.0rc1` archive byte for byte. Its scratch extraction passed the ZIP manifest check, four automated numerical checks and a separate comparison of the reviewer report. [Frozen 2.1.0rc1 verification](EXTENSION_RELEASE_PROOF.md)

The second local prepublication build moves the inset and legend in panel (a) of the head-on budget figure. It contains the updated plotting coordinates and the regenerated PDF and PNG. The numerical inputs, dynamics and tests match the first build byte for byte. Its verification covers the complete ZIP manifest and regeneration of the corrected figure in a separate extraction. Both builds and their SHA-256 values are recorded outside the archives in `research_notes/Авторская правка и выпуск/software_validation.md` in the project workspace.

The third local prepublication build updates only metadata and documentation after the depositor supplied the old Zenodo description. It describes the current manuscript and circular-loop model, aligns keywords across JSON/CFF/pyproject, and provides two description variants, funding and creator details, and precise related-work settings. The old `Is supplement to` link to `v1.0.0` should be removed from the deposit form. The scientific code, tests, numerical data and figures are unchanged from build 02. Use the newest verified ZIP for upload. [Zenodo metadata checklist](ZENODO_METADATA_RU.md)

The associated manuscript package is prepared in `revision_package/pop_author_revision_2026-11-22/` outside this software repository. Check the wording of the manuscript's availability statement after the published Zenodo record and its downloadable ZIP are verified. [Release steps](../RELEASING.md) · [Manual PyCharm and Zenodo workflow (Russian)](PYCHARM_ZENODO_RU.md)
