# Staying well and getting well

## AMP SCZ Release 4.0 clinical replication package

This package reproduces the behavioural manuscript analyses, the descriptive table, Figures 1–5 and Supplementary Figure S1. It combines the study team's Python analysis code with the additional sensitivity analyses and plotting scripts. The optional exploratory analyses are separate. No research data, identifiers, access credentials, manuscript files or precomputed output files are included. Numerical tests contain selected aggregate benchmarks.

## Quick start

Extract the ZIP. Open a terminal in the folder containing run_analysis.py. Use 64-bit CPython 3.12 and a fresh virtual environment on an authorised computer. Python 3.12.14 was used for the verification run.

On Windows PowerShell, run

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe test_coding.py
    .\.venv\Scripts\python.exe run_analysis.py "path/to/Release4" results
    .\.venv\Scripts\python.exe verify.py results
    .\.venv\Scripts\python.exe plots/render.py results

On macOS or Linux, run

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python test_coding.py
    .venv/bin/python run_analysis.py "path/to/Release4" results
    .venv/bin/python verify.py results
    .venv/bin/python plots/render.py results

Replace "path/to/Release4" with the directory containing the original 15 tables. Use a fresh output directory for each analysis. The output directory must be outside the data directory. Below, "python" means the interpreter in that environment.

## Input files

Obtain the controlled-access data independently through the study's authorised access arrangements. Keep the original tab-delimited files, header row, data dictionary row, row order and file names. Do not first open and resave the input in a spreadsheet application.

    ndar_subject01.txt     cssrs01.txt         clgry01.txt
    pss01.txt              oasis01.txt         ampscz_psychs01.txt
    gfs01.txt              sri01.txt           ampscz_pps01.txt
    ampscz_dim01.txt       ampscz_nsipr01.txt  socdem01.txt
    ampscz_iqa01.txt       penncnb01.txt       medhi01.txt

The main workflow uses only Release 4.0. Participant-level data are processed in memory. Keep generated aggregate tables and figures within the approved research environment and review small cells before any external release.

## What each command does

- test_coding.py uses 13 synthetic examples, including the distinction between remission and escalation when follow-up ideation is zero. It needs no research files.
- run_analysis.py reads the 15 files, checks sample counts and uniqueness, and writes 19 aggregate CSVs under results/tables. A completed run creates results/run.json with versions, seeds and settings. Allow a few minutes for the full run.
- verify.py checks 70 counts and estimates. A discrepancy triggers a nonzero exit code with expected and observed values. The behaviour checks use the harmonised visit-selection rule below. The imputation checks use the rounded values in the manuscript. This is a regression test of computational results. It does not assess model validity.
- plots/render.py reads estimates from the new CSVs and writes PDFs and 300 dpi PNGs under results/figures. Use --tiff for 800 dpi TIFFs. Install Arial locally to reproduce the typography. If it is unavailable the scripts use DejaVu Sans. Rerendering replaces figure files in the corresponding output folder.

## Where to find the estimates

| Manuscript item | CSV stem or prefix in results/tables |
| --- | --- |
| Figure 1 and participant flow | 01_sample_flow, 06_course_counts |
| Supplementary Table 1 | 02_table1 |
| Figure 2A and pooled interaction | 07_h3_asymmetry |
| Figure 2B–C and observed quintile proportions | 09_h2_absolute_risk |
| Figure 3A and adversity–stress models | 05_h2_load_course |
| Figure 3B–C, medication and component omissions | 08_h3_sensitivity |
| Figure 3B, thresholded and binary multiple imputation | 08b_h3_imputation, 08c_h3_imputation_binary |
| Figure 3B, complete behaviour and ideation only | 08d_behaviour, 08e_availability |
| Figure 4A, baseline correlations and shared-variable comparison | 03_h1_specificity |
| Figure 4B, ordinal and matched distributions | 03b_h1_robustness |
| Figure 5A–B and repeated measurements | 10_h4_state |
| Figure 5C and history groups | 11_h5_history |
| Supplementary Figure S1, both sets of nine models | 04_h1_correlates |
| Follow-up cognitive models and attrition | 14_cognition, 17_attrition |
| Prior visit sort, for comparison only | audit_legacy_visit_sort |

The table uses 1,651 for the all-CHR-P column. The Results use 1,647 for comparisons among participants with classifiable baseline ideation. The pooled complete-case model has 1,273 participants. The quintiles require an observed composite and a classifiable follow-up outcome, so their denominator is larger.

Variable names reflect the original scripts. "resource_score" is the six-component baseline psychosocial and clinical composite. "load3" is the adversity–stress score requiring at least three of four components. "onset" includes emergence or recurrence. "recovery" denotes the group with baseline ideation. The pooled model estimates non-remission in this group. Separate recovery models and descriptive proportions use remission. The ratio is the non-remission OR divided by the emergence or recurrence OR. The legacy history label "past thoughts, no behaviour" includes interrupted and aborted attempts without a recorded actual attempt. "Past suicidal behaviour" in that grouping means an actual attempt. For the baseline correlates, use the network-adjusted rows in 04 rather than the additional exploratory cognition rows in 14.

## Reproducibility and differences from the draft

The verification run reproduced the main interaction ratio of 1.68 (95% CI 1.22–2.31) and the functioning correlations of .16 for ideation and .23 for depression. The shared-variable comparison used 1,527 people. The test is the Meng–Rosenthal–Rubin comparison. Older tables use the label "Steiger Z".

The primary workflow prioritises eligible baseline PSYCHS scores over screening and preserves descending NDA dataset identifier order within each visit. The earlier standalone behaviour script used a non-stable visit sort. In the verification data it selected different scores for three participants. With the same rule across all models the complete-behaviour ratio is 1.66 (95% CI 1.21–2.28) and the ideation-only ratio is 1.67 (95% CI 1.22–2.30). The previous draft reports 1.66 (1.21–2.29) and 1.68 (1.22–2.30). The earlier sort can depend on library versions. To inspect it, see audit_legacy_visit_sort.csv or run

    python plots/render.py results --legacy-behaviour

This writes results/figures-legacy and changes only the two behaviour inputs to Figure 3B. Use the default harmonised analysis for a consistent rerun.

The authors' analysis log lists Python 3.11.18, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, statsmodels 0.15.0 and scikit-learn 1.9.1. The installed environment used to check this package is documented in requirements.txt. It reproduced both imputation estimates to manuscript precision. An older environment with scikit-learn 1.2.2 gave 1.61 and 1.45 instead of 1.64 and 1.46 despite the same seed. Several libraries differed. Use the pinned versions and retain run.json. Check file order and version differences before changing the analysis.

The seed is 20261211. The full run uses 20 imputations per method, 1,000 bootstrap samples and 100 tie-breaking repetitions. The default ordinal fitter optimises the same proportional-odds likelihood using an analytic gradient. To run the slower original statsmodels implementation, use

    python run_analysis.py "path/to/Release4" results-reference --reference-ordinal

For a short installation test use a different output directory. Verification and plotting reject abbreviated runs.

    python run_analysis.py "path/to/Release4" smoke --quick

## Optional exploratory work

Run these separately from the manuscript analyses. These checks do not establish prospective selection of the six components or independent validation.

    python exploratory.py "path/to/Release4" exploratory-results

This estimates each individual component and every multicomponent subset, including the full score, on the common complete-case sample and on available cases. It adjusts for multiple comparisons separately for the six individual components and the 56 subsets with two to five components, for each sample and effect.

To also compare participants newly present in Release 4.0 with those present in Release 3.0, provide the separately authorised earlier ndar_subject01.txt directory.

    python exploratory.py "path/to/Release4" exploratory-with-membership --compare-release3 "path/to/Release3"

The older release supplies membership indicators only. All measures and outcomes come from Release 4.0. The two identifier fields must agree on membership. The new-participant analysis has a small complete-case sample.

## Source files

The amp_resilience directory contains input processing, configuration, scoring, models, statistics and ordinal optimisation. The plots directory contains the figure functions and their entry point. All main figures are rebuilt from aggregate results. No private folders or external analysis archives are required.
