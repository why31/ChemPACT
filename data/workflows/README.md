# Workflow environment data

The 14 interactive L3 tasks in `../benchmark/chempact_benchmark.json` refer to
the JSON packets in this directory. Each packet provides data for the
corresponding environment; `workflow_spec` in the benchmark defines the
actions and expected interaction. The route packet reads
`source_cache/paroutes_stock_n1.txt` relative to this directory.

The route examples and stock list are derived from PaRoutes 2.0 n1 by Samuel
Genheden (Zenodo record 7341155, DOI: 10.5281/zenodo.7341155), licensed under
CC BY 4.0. The reaction-condition examples use data from Shields et al.,
“Bayesian reaction optimization as a tool for chemical synthesis,” *Nature*
590, 89–96 (2021), DOI: 10.1038/s41586-021-03213-y; the associated EDBO code
is MIT-licensed and ORD data are licensed under CC BY-SA 4.0. Molecular-screen
examples use graph rules and descriptors calculated with RDKit 2025.09.3.
Record-retrieval examples are constructed teaching records, and the analytical
control examples are deterministic simulations; their values are not reports
of real experiments.

The repository's Apache-2.0 license does not replace the source licenses and
attribution requirements listed above.
