# Dendro

@AGENTS.md

## Filing Conventions

Every artifact has a home before it is written. If nothing below fits, extend this table first. Nothing new goes to the top level.

| Kind | Home | In git |
| --- | --- | --- |
| **Raw inputs** | | |
| Archive files of the classic reference set | `data/reference/<state>/` | only the manifest |
| Archive files of the reference network | `data/network/files/` | no; `catalog.json` holds URLs and SHA-256 |
| Downloads for one validation study | `data/local_validation/<study>/` | no |
| Small public collections that tests or documents need | `data/validation_crn/`, `data/walpole_open_sources/`, `tests/fixtures/` | yes, with a manifest |
| Your own scans, sessions and measurements | `data/samples/<building>/` | no |
| **Synthesized outputs** | | |
| How something works, what was found, what is missing | `docs/<topic>.md` | yes |
| Inventories that such a document draws on | `docs/resources/` | yes |
| Results of a validation study | `docs/validation/<study>/`: `README.md` plus the CSV and JSON files that a script wrote | yes |
| **Session artifacts** | | |
| Open work and its history | `.beads/` | yes |
| Rules, selections and corrections that a study depends on | next to its data, such as `data/network/protocol.json` | yes |
| Decisions | the document that they concern | yes |
| Transcripts, trial scripts, intermediate results | the scratch folder of the session, never the repository | no |
| **Generated assets** | | |
| Package code, and data that ships with it | `src/dendro/` | yes |
| Scripts that build data or repeat a study | `scripts/` | yes |
| Pictures that a document shows | `docs/images/`; figures of a study stand next to its results | yes |
| Built wheels | `dist/` | no |

Two rules keep results trustworthy:

- A published study and a frozen file (`selection.json`, `reference-v1.json`, `reference-v2.json`, `protocol.json`, `blind-test.md`, `sealed.json`) never change. A new run with other data or rules gets a new folder or a new version number.
- Every downloaded file is recorded with its URL and SHA-256.
