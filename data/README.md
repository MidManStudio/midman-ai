# data

Manifests and instructions only. Bulk datasets and model weights are not committed to this repository.

## `manifest.txt`

On 2026-11-06 thirteen documentation and exercise sources were added by hand, and `open-guides/og-aws` (CC-BY-4.0) became acceptable. On 2026-11-07 seven more were added: four repositories of the user (`DixScript-Rust`, `mid-engine`, `ubel_stratum`, `msx`) and three Rust documents (`rust-cookbook`, `too-many-lists`, `learn-wgpu`). The manifest now has 565 sources, of which 501 pass the policy (394 Rust and 107 shell, 21 of them with no license). See `Documentation sources` and `Own repositories` below.

The current manifest was built on 2026-10-27 with the commands the `Ingest` workflow's discover mode runs (here run in a sandbox, not on GitHub): 300 repositories from the most downloaded crates on crates.io, 100 Rust repositories by stars and 150 shell repositories by stars, where some repositories were in two lists, one renamed repository was dropped as the same commit and two repositories of generated code were left out. That makes 545 sources, of which `check_manifest` accepts 480. Nothing has been fetched from this list on GitHub yet.

The sources the training corpus is built from: one record per repository, each with the URL, the commit it is pinned to, its license as an SPDX expression, the date it was listed and its category (`rust` or `shell`). The format is the one `midman-data` reads (`crates/midman-data/src/manifest.rs`, described in `docs/midman-data.md`).

- The license of a record is what the listing said. For Rust repositories found by the GitHub search whose license GitHub could not name, it is the license declared in the root `Cargo.toml`.
- A license of `NONE` means the listing found no license. The project uses such a source unless its own files say otherwise (the `Ingest` workflow looks, and says what it found); a source that was flagged, that you have read and want to keep, goes in `notices-reviewed.txt`. A license of `NOASSERTION` means a license file exists that could not be identified, and that source is refused.
- It is a proposal until you have read it: a source is removed by deleting its record (the blank line and the six lines after it), and a source is refused at fetch time if the license policy does not accept its license, so a record that stays in is not necessarily used.
- To see which sources the policy accepts and what they would give, run the `midman-ai Ingest` workflow (mode `measure`). To make a new proposal, run it in mode `discover` and put the manifest it uploads here.
- Details of the commands and the workflow: `docs/ci-and-workflows.md`, section `ingest.py` and `ingest.yml`.

## Documentation sources

The policy for documentation and web sources is the user's decision of 2026-11-06: permissive licenses, and public domain is fine. In practice that is the code list (permissive plus the MPL and LGPL families) and Creative Commons Attribution 3.0 and 4.0, which asks for credit as MIT asks for a notice. A source under CC BY is used for its documentation only, never for code. Not accepted: share-alike (CC BY-SA, GFDL), non-commercial, no-derivatives, all rights reserved, and, unlike code repositories, a page or site with no stated license.

- `docs-candidates.json`: the 17 sources chosen by hand. Each entry has a `note` saying where its license was read; the files were read in a clone on 2026-11-06. Running the `Ingest` workflow in discover mode adds this file to its candidates, so a new manifest keeps them.
- `docs-sources.txt`: the 14 of them that give documentation and no code (`ingest.py files --docs-only`). `exercism/rust` and `exercism/bash` are the two that are also code sources.
- `skip-paths.txt`: files left out (`ingest.py files --skip-paths`); today the translated pages of `tldr-pages/tldr`.

Read and not added:

- `rust-lang/rfcs`: its README says it is "currently in the process of being licensed" under MIT or Apache-2.0 and that only some parts already are. Adding it needs a decision.
- `rust-embedded/book`: the prose is CC BY-SA 4.0 (share-alike); only the code samples are MIT or Apache-2.0.
- `jlevy/the-art-of-command-line`: CC BY-SA (no license file at the top of the repository).
- `oilshell/oil`: its license file covers the Oil code only and says the vendored Python and other parts have their own licenses.
- `rust-lang/rustlings`: MIT, but the exercises are deliberately broken code. Can be added if wanted.
- Stack Overflow: its user content is CC BY-SA 4.0, and its data dump has been put behind an agreement not to train AI (2024). Not added.
- Web crawling, forums and the user's own sites: nothing is crawled yet. The plan is in `docs/midman-data.md`, section `Web sources`.

## Own repositories

`own-candidates.json` lists the user's four public repositories that were not yet sources: `Mid-D-Man/DixScript-Rust` (MIT), `Mid-D-Man/mid-engine`, `MidManStudio/ubel_stratum` and `Mid-D-Man/msx`. Their code and their `docs/` are the text of the user's documentation sites, so a source is a better way in than a crawl. They are ordinary code and documentation sources, with these points to settle:

- `mid-engine` and `ubel_stratum` have no license file, so they are listed as `NONE`, which the project accepts for sources whose own files say nothing against use (the notices scan read all three unlicensed ones on 2026-11-07 and found nothing).
- `msx` has a `LICENSE` file, but it holds the error text of a failed download of an MIT template, not a license, so GitHub cannot name one and it is listed as `NONE` as well. The file should be replaced with a real license.
- Measured on clones (2026-11-07): 17.0 MB of Rust code and 2.6 MB of documentation. That is about 1 percent of the 1.5 GB of Rust code, and a sample draws about a seventh of everything, so these repositories are a thin part of what a run reads. `data/own-sources.txt` lists them as a group, and `ingest.py files --group own=data/own-sources.txt --reserve code:own=5` (the `reserve` input of the Train workflow) gives them a guaranteed share of the sample.

Sites the user named on 2026-11-07, and what was found:

- `msx-1xv.pages.dev` is reachable and is built from `Mid-D-Man/msx`.
- `ubel_stratum-docs.pages.dev`: the fetch tool reported that the site disallows automated access, so a crawler that obeys `robots.txt` could not take it. The hostname has an underscore, which a Cloudflare Pages project name cannot have, so the address may be mistyped. Its documents are in `MidManStudio/ubel_stratum` (`docs/`).
- `mid-enigine.github.io` did not load (probably mistyped). The mid-engine documents are in `Mid-D-Man/mid-engine` (`docs/`).

Other permissively licensed documentation found, with the license read from the project's own statement: Go by Example (CC BY 3.0, `mmcgrana/gobyexample`), the Godot manual (CC BY 3.0 except its `classes/` folder, `godotengine/godot-docs`) and the Python documentation (PSF License 2.0, with the code examples also under 0BSD from 3.8.6). They are not added because a source has a category of `rust` or `shell` and these are neither; a category for other languages and game documentation is not built. The Bash Hackers wiki is out: its original site said GFDL 1.3 and its archive says GPL-3.0-or-later. Every permissive site found has a repository, so no crawler was needed for any of them.

Sources of category `english` (`standardebooks/...`) are public-domain books, added by hand with a pinned revision. `ingest.py fetch` turns their XHTML into plain text; see `docs/ci-and-workflows.md`, `ingest.py`.
