# ChemPACT Data

This directory contains the public benchmark definition and the structured
tables used for the analyses reported with ChemPACT.

## Benchmark

`benchmark/chempact_benchmark.json` contains 225 task families (900 tasks).
The 157-family ChemPACT-Core set (628 tasks) is joined by a 68-family
extension (272 tasks). Each family includes its chemical-difficulty label and
four levels (L0--L3), with the task description, question, reference answer,
and grading schema. Fourteen L3 tasks also include a `workflow_spec` that
defines their interactive actions, state, and stopping rules.

`workflows/` contains the public data referenced by those workflow
specifications, including four environment packets and the PaRoutes stock
list used by the route tasks. Packet paths in `workflow_spec.packet_file` are
relative to the repository root. Internal audit records, seed records, and
generation logs are not included.

## Results

`analysis_tables/` contains aggregate and prompt-level CSV tables for model
scores, fine-grained instruction-following measures, reference-preference and
hidden-state diagnostics, training ablations, steering experiments, and
bootstrap summaries. These tables report the 157-family ChemPACT-Core
analyses; they are not recalculated results for the 225-family release.
They are structured analysis outputs rather than raw model generations or
API logs.

## Reuse

The benchmark JSON can be loaded as a list of task-family objects. Questions
are intended to be evaluated independently at each level. The grading schemas
define the chemical-correctness, instruction-following, and fine-grained
constraint checks used by the benchmark. Interactive L3 tasks additionally
require an environment that implements the actions and transitions specified
in each `workflow_spec` and uses its referenced packet data.
