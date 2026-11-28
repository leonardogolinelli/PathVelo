# Bundled Offline Gene-Set Panels

LineageVI bundles three compact, permissive-license (CC0 1.0 / CC BY 4.0) gene-set
collections directly inside the package so users can run `lvi.pp.preprocess(adata)`
completely offline — including in air-gapped HPC, Docker, academic, or commercial
environments — without querying external web APIs:

| Built-in name | File | Source | License |
|---|---|---|---|
| `"reactome"` *(default)* | `Reactome_Pathways_2024.gmt` | Reactome Pathway Database (Milacic et al., *NAR* 2024) | CC0 1.0 Public Domain |
| `"hallmark"` | `MSigDB_Hallmark_2020.gmt` | MSigDB Hallmark gene sets (Liberzon et al., *Cell Systems* 2015) | CC BY 4.0 |
| `"go_bp"` | `GO_Biological_Process_2025.gmt` | Gene Ontology Consortium Biological Process (2025) | CC BY 4.0 |

All three collections explicitly permit both academic and commercial redistribution
and use (with attribution for CC BY 4.0 collections). Custom `.gmt` files or Python
`dict[str, list[str]]` mappings can always be passed directly to
`lvi.pp.preprocess(adata, gene_sets=...)` and `lvi.pp.add_gene_programs(adata, gene_sets=...)`.
