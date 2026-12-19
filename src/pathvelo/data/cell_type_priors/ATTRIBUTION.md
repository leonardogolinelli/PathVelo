# Bundled Offline Cell-Type Marker Priors

PathVelo bundles five compact, permissive-license (CC BY 4.0) human cell-type marker prior packs
for zero-shot, prior-guided annotation via `pv.tl.annotate_cell_types(adata, prior=...)`
without requiring internet access or labeled reference datasets:

| Built-in name | File | Species | Source | Version | License |
|---|---|---|---|---|---|
| `"broad_lineages"` | `broad_lineages.json` | human | Cell Ontology canonical markers (PathVelo) | 1.0 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `"pbmc"` | `pbmc.json` | human | Cell Ontology canonical markers (PathVelo) | 1.0 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `"immune"` | `immune.json` | human | Cell Ontology canonical markers (PathVelo) | 1.0 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `"asctb_pancreas"` | `asctb_pancreas.json` | human | HuBMAP Human Reference Atlas ASCT+B (`purl.humanatlas.io/asct-b/pancreas`) | v1.5 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `"asctb_lung"` | `asctb_lung.json` | human | HuBMAP Human Reference Atlas ASCT+B (`purl.humanatlas.io/asct-b/lung`) | v1.6 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

All bundled packs are generated reproducibly by `scripts/build_cell_type_priors.py`:
- **HuBMAP ASCT+B packs** (`asctb_pancreas`, `asctb_lung`) parse upstream `gene_marker_list`
  entries directly from official HuBMAP ASCT+B JSON-LD releases, resolve `HGNC:` identifiers
  to official HGNC symbols using the HGNC Complete Gene Set (CC0 1.0 Public Domain), retain
  cell types with `>= 3` unique HGNC genes, and drop exact-duplicate or strict-subset marker
  sets deterministically.
- **Cell Ontology canonical packs** (`broad_lineages`, `pbmc`, `immune`) provide compact, explicit
  positive and negative (`pos`/`neg`) lineage rules anchored to official Cell Ontology (`CL:`)
  identifiers for human pan-tissue compartments, peripheral blood, and bone marrow immune lineages.

All five built-in packs use human HGNC symbols (`species: "human"`). For mouse or other non-human
datasets, pass a species-matched custom `dict` (`{cell_type: {"pos": [...], "neg": [...]}}`),
`.json` file, or `.gmt` file (e.g., MSigDB C8 CC BY 4.0) — or a local HuBMAP ASCT+B JSON-LD table
via `pv.pp.parse_asctb_json(...)` — directly into `pv.tl.annotate_cell_types(...)`.
