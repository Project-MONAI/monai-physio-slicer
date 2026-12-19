# Publish and submit to Slicer's Extensions Catalog

The **MONAIPhysio** extension holds three Python scripted modules in Slicer's
**Simulation** category: USD Export, Simulation and Aortic Flow. The
[README](../README.md) describes them, their requirements and their downloads.

## Repositories

| Remote | Repository | Use |
| --- | --- | --- |
| `upstream` | [Project-MONAI/monai-physio-slicer](https://github.com/Project-MONAI/monai-physio-slicer) | Canonical source. The catalog builds from it. |
| `aylward` | [aylward/monai-physio-slicer](https://github.com/aylward/monai-physio-slicer) | Maintainer fork. Changes are pushed here. |
| | [Slicer/ExtensionsIndex](https://github.com/Slicer/ExtensionsIndex) | Slicer's catalog. Entries go in by pull request from [aylward/Slicer-ExtensionsIndex](https://github.com/aylward/Slicer-ExtensionsIndex). |

Upstream branches and tags:

| Name | Use |
| --- | --- |
| `main` | Development. The Slicer Preview catalog entry builds it. |
| `5.12`, `5.10` | What the Slicer 5.12 and 5.10 Stable entries build. Move them only to commits checked in that Slicer release. |
| `<version>` tags | Releases, bare version (`2026.12.0`, no leading `v`). |
| `Data` tag | Its GitHub release hosts the sample data and torch-scatter wheels. Keep it; the modules download from it. |

## Contribute a change

```sh
git fetch upstream
git checkout -b my-change upstream/main
# edit, test, commit
git push -u aylward my-change
```

Open a pull request from the fork branch to upstream `main`.

## Check before a release

1. Run the unit tests: `python -m unittest discover -s tests -v`.
2. Run [`tools/slicer_validation.py`](../tools/slicer_validation.py) in each
   Slicer release the catalog lists. Its docstring gives the phases and the
   command. It installs several GB into Slicer's Python, so use an
   installation you can restore.
3. Run the cardiac and combined simulations by hand; the script does not
   cover them.
4. Update the **Status** line of the README with what was tested. Do not call
   untested Slicer releases, platforms or GPUs supported.
5. Check that the category (`Simulation`), repository URL and lack of build
   dependencies agree between [CMakeLists.txt](../CMakeLists.txt) and
   [ExtensionsIndex/MONAIPhysio.json](../ExtensionsIndex/MONAIPhysio.json).

Slicer's extension factory builds the extension every night on Windows, macOS
and Linux and runs the generic module tests and the modules' self-tests
([CDash](https://slicer.cdash.org)). It has no GPU and does not install
MONAI-Physio, so it does not run the workflows. There is no other CI.

## Release

Each release requires exactly the MONAI-Physio release of the same version
(`MONAI_PHYSIO_VERSION` in
[runtime.py](../MONAIPhysioExportUSD/MONAIPhysioLib/runtime.py) and
`Resources/requirements.txt`).

1. In the fork, commit the changes on a branch `release_<version>`.
2. Do the checks above.
3. Push the branch and open a pull request to upstream `main`.
4. After the merge, tag the merge commit with the bare version, move the
   `5.12` and `5.10` branches to it, and write the GitHub release notes.
5. Check that the icon and screenshot URLs in
   [CMakeLists.txt](../CMakeLists.txt) resolve.

The extension factory picks up the new commits at its next nightly build.

## Submit the catalog entries

One entry per ExtensionsIndex branch. The entries differ only in
`scm_revision`, a branch name, so later updates need only a push here.

| ExtensionsIndex branch | Slicer | `scm_revision` |
| --- | --- | --- |
| `main` | Preview | `main` |
| `5.12` | 5.12 Stable | `5.12` |
| `5.10` | 5.10 Stable | `5.10` |

1. In the ExtensionsIndex fork, create one branch from each of those upstream
   branches.
2. Copy [ExtensionsIndex/MONAIPhysio.json](../ExtensionsIndex/MONAIPhysio.json)
   to the root of each and set its `scm_revision`.
3. Check each file against the
   [schema](https://github.com/Slicer/ExtensionsIndex/blob/main/schemas/slicer-extension-catalog-entry-schema-v1.0.2.json),
   push, and open one pull request per branch with the **New extension**
   template. Describe the modules, the downloads and GPU requirements (README),
   the repository name (below) and what was tested. Tick only the checklist
   items that are met.
4. After the merge, follow the CDash results, then install from the
   **Extensions Manager** in each Slicer release.

Points the checklist asks about:

- **Downloads.** The modules download only after the user confirms, from
  PyPI, download.pytorch.org, data.pyg.org, Hugging Face, MONAI-Physio's and
  TotalSegmentator's download locations and this repository's `Data` release.
  Nothing is uploaded. The README lists each download.
- **Repository name.** Slicer asks for `Slicer<ExtensionName>`. This
  repository is `monai-physio-slicer` because every MONAI-Physio repository in
  the Project-MONAI organization starts with `monai-physio`, so they are found
  together.

## Repository settings

Set by the upstream repository's administrators, as Slicer's Tier 1 checklist
asks:

- the topic `3d-slicer-extension`;
- a description, for example `3D Slicer extension for simulating
  physiological motion and exporting to Omniverse (OpenUSD) with
  MONAI-Physio.`;
- the repository URL as homepage;
- Wiki, Projects and Discussions disabled when unused. Keep Releases visible,
  for the `Data` assets.

If the repository is renamed or moved, update the README links, the homepage,
icon and screenshot URLs in [CMakeLists.txt](../CMakeLists.txt), `RELEASE_URL`
in [runtime.py](../MONAIPhysioExportUSD/MONAIPhysioLib/runtime.py), and
`scm_url` in every catalog entry.

## References

- [Extension development and distribution](https://slicer.readthedocs.io/en/latest/developer_guide/extensions.html)
- [Submission checklist](https://github.com/Slicer/ExtensionsIndex/blob/main/.github/PULL_REQUEST_TEMPLATE.md)
