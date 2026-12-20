# Bundled Offline Gene-Set Panels

PathVelo bundles three compact, permissive-license (CC0 1.0 / CC BY 4.0) gene-set
collections directly inside the package so users can run `pv.pp.preprocess(adata)`
completely offline — including in air-gapped HPC or containerized environments —
without querying external web APIs:

| Built-in name | File | Source | Upstream License |
|---|---|---|---|
| `"reactome"` *(default)* | `Reactome_Pathways_2024.gmt` | Reactome Pathway Database (Milacic et al., *NAR* 2024) | [CC0 1.0 Public Domain](https://creativecommons.org/publicdomain/zero/1.0/) |
| `"hallmark"` | `MSigDB_Hallmark_2020.gmt` | MSigDB Hallmark gene sets (Liberzon et al., *Cell Systems* 2015) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `"go_bp"` | `GO_Biological_Process_2025.gmt` | Gene Ontology Consortium Biological Process (2025) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The upstream Reactome, MSigDB Hallmark (Category H), and Gene Ontology Biological Process
collections are released under CC0 1.0 and CC BY 4.0 respectively (with attribution required
for CC BY 4.0 collections). In `v0.19.x`, these three GMT files correspond to the exact
year-stamped Enrichr GMT exports used in the PathVelo preprint benchmarks for exact numerical
reproducibility. Custom `.gmt` files or Python
`dict[str, list[str]]` mappings can always be passed directly to
`pv.pp.preprocess(adata, gene_sets=...)` and `pv.pp.add_gene_programs(adata, gene_sets=...)`.
