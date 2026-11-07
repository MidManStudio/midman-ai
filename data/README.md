# data

Manifests and instructions only. Bulk datasets and model weights are not committed to this repository.

## `manifest.txt`

On 2026-11-06 thirteen documentation and exercise sources were added by hand (558 sources, of which 494 pass the policy: 387 Rust and 107 shell, 18 of them with no license), and `open-guides/og-aws` (CC-BY-4.0) became acceptable. See `Documentation sources` below.

The current manifest was built on 2026-10-27 with the commands the `Ingest` workflow's discover mode runs (here run in a sandbox, not on GitHub): 300 repositories from the most downloaded crates on crates.io, 100 Rust repositories by stars and 150 shell repositories by stars, where some repositories were in two lists, one renamed repository was dropped as the same commit and two repositories of generated code were left out. That makes 545 sources, of which `check_manifest` accepts 480. Nothing has been fetched from this list on GitHub yet.

The sources the training corpus is built from: one record per repository, each with the URL, the commit it is pinned to, its license as an SPDX expression, the date it was listed and its category (`rust` or `shell`). The format is the one `midman-data` reads (`crates/midman-data/src/manifest.rs`, described in `docs/midman-data.md`).

- The license of a record is what the listing said. For Rust repositories found by the GitHub search whose license GitHub could not name, it is the license declared in the root `Cargo.toml`.
- A license of `NONE` means the listing found no license. The project uses such a source unless its own files say otherwise (the `Ingest` workflow looks, and says what it found); a source that was flagged, that you have read and want to keep, goes in `notices-reviewed.txt`. A license of `NOASSERTION` means a license file exists that could not be identified, and that source is refused.
- It is a proposal until you have read it: a source is removed by deleting its record (the blank line and the six lines after it), and a source is refused at fetch time if the license policy does not accept its license, so a record that stays in is not necessarily used.
- To see which sources the policy accepts and what they would give, run the `midman-ai Ingest` workflow (mode `measure`). To make a new proposal, run it in mode `discover` and put the manifest it uploads here.
- Details of the commands and the workflow: `docs/ci-and-workflows.md`, section `ingest.py` and `ingest.yml`.

## Documentation sources

The policy for documentation and web sources is the user's decision of 2026-11-06: permissive licenses, and public domain is fine. In practice that is the code list (permissive plus the MPL and LGPL families) and Creative Commons Attribution 3.0 and 4.0, which asks for credit as MIT asks for a notice. A source under CC BY is used for its documentation only, never for code. Not accepted: share-alike (CC BY-SA, GFDL), non-commercial, no-derivatives, all rights reserved, and, unlike code repositories, a page or site with no stated license.

- `docs-candidates.json`: the 14 sources chosen by hand. Each entry has a `note` saying where its license was read; the files were read in a clone on 2026-11-06. Running the `Ingest` workflow in discover mode adds this file to its candidates, so a new manifest keeps them.
- `docs-sources.txt`: the 12 of them that give documentation and no code (`ingest.py files --docs-only`). `exercism/rust` and `exercism/bash` are the two that are also code sources.
- `skip-paths.txt`: files left out (`ingest.py files --skip-paths`); today the translated pages of `tldr-pages/tldr`.

Read and not added:

- `rust-lang/rfcs`: its README says it is "currently in the process of being licensed" under MIT or Apache-2.0 and that only some parts already are. Adding it needs a decision.
- `rust-embedded/book`: the prose is CC BY-SA 4.0 (share-alike); only the code samples are MIT or Apache-2.0.
- `jlevy/the-art-of-command-line`: CC BY-SA (no license file at the top of the repository).
- `oilshell/oil`: its license file covers the Oil code only and says the vendored Python and other parts have their own licenses.
- `rust-lang/rustlings`: MIT, but the exercises are deliberately broken code. Can be added if wanted.
- Stack Overflow: its user content is CC BY-SA 4.0, and its data dump has been put behind an agreement not to train AI (2024). Not added.
- Web crawling, forums and the user's own sites: nothing is crawled yet. The plan is in `docs/midman-data.md`, section `Web sources`.
