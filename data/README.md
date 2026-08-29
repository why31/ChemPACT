# ChemPACT Data

This directory contains the public benchmark definition and the structured
tables used for the analyses reported with ChemPACT.

## Benchmark

`benchmark/chempact_benchmark.json` contains 157 task families (628 tasks).
Each family includes its chemical-difficulty label and four self-contained
levels (L0--L3). Each level provides the task description, question,
reference answer, and grading schema. The published file contains the final
screened benchmark items; internal audit records, seed records, and generation
logs are not included.

## Results

`analysis_tables/` contains aggregate and prompt-level CSV tables for model scores,
fine-grained instruction-following measures, reference-preference and
hidden-state diagnostics, training ablations, steering experiments, and
bootstrap summaries. These are structured analysis outputs rather than raw
model generations or API logs.

## Reuse

The benchmark JSON can be loaded as a list of task-family objects. Questions
are intended to be evaluated independently at each level. The grading schemas
define the chemical-correctness, instruction-following, and fine-grained
constraint checks used by the benchmark.
