# Measuring Revision: Stylometric Evidence from Richard Crashaw's Early and Posthumous Editions

This repository contains selected reproducibility materials, corpus metadata,
final analysis scripts, and canonical derived outputs supporting the MSc Data
Science (Digital Humanities) research project:

**Measuring Revision: Stylometric Evidence from Richard Crashaw's Early and
Posthumous Editions**

Durham University, 2026.

## Project overview

This project investigates whether poems by Richard Crashaw that underwent
identifiable cross-version revision show greater stylometric movement than
poems that remained substantially unchanged.

The principal analysis compares paired textual witnesses using Burrows'
Delta based on high-frequency word distributions. It also evaluates the
sensitivity of the results to text length, repeated source poems, corpus
composition, and textual witness provenance.

The project treats stylometric distance as relational evidence rather than
direct evidence of authorial intention. Quantitative results are therefore
interpreted alongside textual witnesses, editorial history, and close reading.

## Analytical design

The main workflow includes:

- revised cross-version poem pairs and unchanged control pairs;
- 500-target analysis units;
- exact-250 and exact-500 length-controlled sensitivity analyses;
- up to 100 most frequent words with 50% culling;
- Burrows' Delta paired-version distances;
- exact permutation tests;
- bootstrap confidence intervals;
- Cliff's delta effect sizes;
- source-balanced analysis;
- leave-one-source-out robustness checks;
- 1648-only sensitivity analysis;
- comparison-author stylometry;
- feature-contribution analysis and manually verified close reading.

## Repository structure

```text
metadata/
    Final corpus and case metadata.

provenance/
    Documentation from the final frozen analysis snapshot.

results/
    stylometry/       Final paired Delta distances.
    statistics/       Final inferential and robustness results.
    close_reading/    Final manually verified close-reading record.

scripts/
    Selected final Python scripts supporting the reported workflow.

requirements.txt
    Main Python dependencies used by the selected scripts.

