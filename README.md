# MURSA

## Direction-Aware Multi-View Learning for Unsupervised Software Module Risk Assessment

**MURSA: Multi-View Unsupervised Risk Scoring for Software Assessment**

Dipender Singh and Sandeep Kumar  
Department of Computer Science and Engineering, Indian Institute of Technology Roorkee, India

This repository is the replication package accompanying the manuscript *Direction-Aware Multi-View Learning for Unsupervised Software Module Risk Assessment*. It documents the proposed method, benchmark datasets, metric definitions, semantic view assignments, risk orientations, comparative methods and experimental evaluation.

> **Development snapshot — not yet a verified public release.** The source and archived results are included, but baseline source, approved mappings, dataset verification and experimental provenance remain outstanding. See `Documentation/RELEASE_STATUS.md`.

## Contents

- [Overview](#overview)
- [Research questions](#research-questions)
- [Benchmark datasets](#benchmark-datasets)
- [Dataset sources](#dataset-sources)
- [Data preprocessing](#data-preprocessing)
- [Metric definitions](#metric-definitions)
- [Semantic risk views and metric-risk orientations](#semantic-risk-views-and-metric-risk-orientations)
- [Full MURSA implementation](#full-mursa-implementation)
- [Baseline methods](#baseline-methods)
- [Experimental protocol](#experimental-protocol)
- [Results and statistical analysis](#results-and-statistical-analysis)
- [Repository structure](#repository-structure)
- [Installation and execution](#installation-and-execution)
- [Release verification](#release-verification)
- [Citation](#citation)

## Overview

MURSA is an unsupervised framework for identifying potentially defect-prone software modules using the measurements available within a target project. Unlike supervised within-project or cross-project defect prediction, MURSA does not require target defect labels or labelled source projects during model construction.

The framework organises heterogeneous software metrics into semantic software-risk views. It considers metric-specific risk directions, combines complementary evidence across views while accounting for their dependence, and refines risk scores using local relationships among software modules. The final score can be decomposed into view-level contributions, providing a direct explanation of the evidence supporting each score.

MURSA operates in a **transductive target-release setting**. All metric vectors of the target release are available when risk scores are computed. The scores represent relative risk within that release, not calibrated defect probabilities or predictions for an isolated future module. Ground-truth defect labels are used for post-hoc evaluation, not for constructing the risk model.

The main outputs are:

| Output | Description |
|---|---|
| $s$ | Continuous project-relative module-risk scores |
| $\hat{y}$ | Binary risk predictions obtained using an unsupervised Otsu threshold |
| $\{\widetilde{\phi}^{(m)}\}$ | Refined view-level contributions to each module's final risk score |

The contributions explain MURSA's predictive behaviour and should not be interpreted as causal explanations of software defects.

## Research questions

| RQ | Research question |
|---|---|
| RQ1 | How effective is MURSA compared with existing unsupervised defect prediction methods? |
| RQ2 | How do the major components of MURSA contribute to its predictive performance? |
| RQ3 | How robust is MURSA to its parameter settings, the availability of software-risk views, and misspecification of metric-risk orientations? |
| RQ4 | Are MURSA's view-level risk attributions faithful to its predictive behaviour and stable under perturbations of the target project? |

## Benchmark datasets

The study evaluates 27 target software projects from four widely used benchmark families: JIRA, ReLink, PROMISE and AEEEM. The datasets differ in their project sizes, defect prevalence, number of metrics and available measurement domains.

### Dataset overview

| Dataset | Projects | Number of metrics reported in Table I | Preferred evaluation-label field in the supplied runner |
|---|---:|---:|---|
| JIRA | 9 | 65 | `RealBug` |
| ReLink | 3 | 26 | `isDefective` |
| PROMISE | 10 | 20 | `bug` |
| AEEEM | 5 | 61 | `bugs` |
| **Total** | **27** | — | — |

These counts reproduce Table I of the manuscript. They are not counts of risk-oriented features after preprocessing. The original schema, exclusions, retained features and active views are documented separately. Project-level prevalence ranges from 2.91% to 59.71%, and project size ranges from 32 to 7,914 modules.

### Project-level dataset details

| Dataset | Project | Metrics | Modules | Defective modules (%) |
|---|---|---:|---:|---:|
| JIRA | Activemq-5.0.0 | 65 | 1884 | 15.55 |
| JIRA | Camel-2.10.0 | 65 | 7914 | 2.91 |
| JIRA | Derby-10.2.1.6 | 65 | 1963 | 33.67 |
| JIRA | Groovy-1_5_7 | 65 | 757 | 3.43 |
| JIRA | Hbase-0.94.0 | 65 | 1059 | 20.59 |
| JIRA | Hive-0.10.0 | 65 | 1560 | 11.28 |
| JIRA | Jruby-1.1 | 65 | 731 | 11.90 |
| JIRA | Lucene-2.3.0 | 65 | 805 | 24.35 |
| JIRA | Wicket-1.3.0.a-1 | 65 | 1672 | 6.04 |
| ReLink | Apache | 26 | 194 | 50.52 |
| ReLink | Safe | 26 | 56 | 39.29 |
| ReLink | ZXing | 26 | 399 | 29.57 |
| PROMISE | Ant-1.7 | 20 | 745 | 22.28 |
| PROMISE | Camel-1.0 | 20 | 339 | 3.83 |
| PROMISE | Forrest-0.8 | 20 | 32 | 6.25 |
| PROMISE | Ivy-1.1 | 20 | 111 | 56.76 |
| PROMISE | Jedit-4.1 | 20 | 312 | 25.32 |
| PROMISE | Lucene-2.4 | 20 | 340 | 59.71 |
| PROMISE | Synapse-1.1 | 20 | 222 | 27.03 |
| PROMISE | Velocity-1.6 | 20 | 229 | 34.06 |
| PROMISE | Xalan-2.6 | 20 | 885 | 46.44 |
| PROMISE | Xerces-1.3 | 20 | 453 | 15.23 |
| AEEEM | Equinox | 61 | 324 | 39.81 |
| AEEEM | Jdt | 61 | 997 | 20.66 |
| AEEEM | Lucene | 61 | 691 | 9.26 |
| AEEEM | Mylyn | 61 | 1862 | 13.16 |
| AEEEM | Pde | 61 | 1497 | 13.96 |

Project names follow the manuscript. Actual filenames and identifiers should be recorded in the dataset manifest, including any spelling variants such as Wicket or ZXing used by the original files. Related releases of the same system are treated as separate benchmark targets, and the dependence among related releases is considered in the manuscript's threats to validity.

## Dataset sources

The following are the original dataset references cited in the manuscript. Dataset download locations, exact release identifiers, original filenames, file checksums and redistribution terms should be recorded in the dataset manifest for the final release.

1. **JIRA:** S. Yatish, J. Jiarpakdee, P. Thongtanunam, and C. Tantithamthavorn, "Mining Software Defects: Should We Consider Affected Releases?" *2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE)*, pp. 654–665, 2019.
2. **ReLink:** R. Wu, H. Zhang, S. Kim, and S.-C. Cheung, "ReLink: Recovering Links Between Bugs and Changes," *Proceedings of the 19th ACM SIGSOFT Symposium and the 13th European Conference on Foundations of Software Engineering*, pp. 15–25, 2011.
3. **PROMISE:** T. Menzies, R. Krishna, and D. Pryor, "The PROMISE Repository of Empirical Software Engineering Data," 2015.
4. **AEEEM:** M. D’Ambros, M. Lanza, and R. Robbes, "Evaluating Defect Prediction Approaches: A Benchmark and an Extensive Comparison," *Empirical Software Engineering*, vol. 17, pp. 531–577, 2012.

### Dataset organisation

The `Datasets/` directory contains four dataset-family folders: `JIRA/`, `ReLink/`, `PROMISE/` and `AEEEM/`. Only the 27 selected benchmark project files should be placed under this input directory. Store documentation, metadata tables and processed outputs outside the raw-data directory because the runner recursively discovers supported table files.

The preprocessed data and project-level manifests belong in separate locations. Distribute the original datasets only where their licences permit redistribution. Otherwise, provide the exact retrieval and preparation instructions.

## Data preprocessing

The experimental protocol applies common preprocessing to the benchmark projects:

1. Read each project independently and identify its evaluation-label field.
2. Exclude non-metric identifiers and attributes that directly reveal defect information from the predictor inputs.
3. Treat infinite feature values as missing values.
4. Impute missing feature values using the feature-wise median.
5. Discard constant features.
6. Retain valid numeric software measurements and construct the target-project feature matrix.
7. Keep the binary defect labels separate from the predictor input for post-hoc ROC-AUC and MCC evaluation.

MURSA uses rank-based computations and therefore requires no additional feature scaling. The comparative methods use the same cleaned project data and their documented method-specific configurations.

The supplied evaluation runner additionally resolves and normalises ground-truth labels, omits rows with unusable labels, and skips projects that cannot support the benchmark evaluation. These are evaluation-data handling operations, not a standalone label-free prediction interface. The standalone MURSA implementation must support feature-only scoring without requiring a label column.

The preprocessing documentation should record original and retained column names, excluded fields and reasons, missing-value handling, project/module counts before and after preprocessing, and the final project manifest. Numeric defect counts, where present as the ground truth, are converted to binary defective/non-defective labels for evaluation.

## Metric definitions

See [complete supplied metric descriptions](Metric_Mapping/Metric_Definitions.md). These are original-schema descriptions, not an approved map of scoring inputs.

## Semantic risk views and metric-risk orientations

### Semantic software-risk views

| Abbreviation | View | Interpretation |
|---|---|---|
| SB | Structural burden | Evidence associated with code structure, size and complexity |
| EI | Evolutionary instability | Evidence associated with development activity and change history |
| CC | Coordination complexity | Evidence associated with ownership and developer coordination |
| DE | Dependency exposure | Evidence associated with dependencies and relationships between software entities |

### Active views in the evaluated benchmark families

The following configuration reproduces Table IV of the manuscript.

| Dataset | SB | EI | CC | DE | Active views |
|---|:---:|:---:|:---:|:---:|---:|
| JIRA | ✓ | ✓ | ✓ | — | 3 |
| ReLink | ✓ | — | — | ✓ | 2 |
| PROMISE | ✓ | — | — | ✓ | 2 |
| AEEEM | ✓ | ✓ | — | — | 2 |

Each retained metric is assigned to one semantic view. A view is active only when at least one of its retained, nonconstant metrics has a defined risk orientation. Nonconstant metrics without a defined orientation can contribute to neighbourhood construction within an active view. Unsupported views are not artificially generated or imputed.

### Risk orientations

| Orientation | Meaning |
|---|---|
| `+1` | Relatively high metric values provide risk evidence |
| `-1` | Relatively low metric values provide risk evidence |
| `0` | Deviations towards either tail provide risk evidence |
| `N/A` | No defined directional risk evidence. The metric may contribute to graph construction if eligible. |

An orientation of `0` does not mean unknown or missing. The mapping and orientation rules are based on metric definitions and prior software-engineering knowledge rather than target defect labels.

### Mapping documentation

The final `Metric_Mapping/` directory should provide:

- `Metric_Mapping_and_Orientations.csv`: complete metric-level mapping, risk directions, rationale and references.
- `Project_Active_Views.csv`: active views and retained risk/graph metrics for all 27 projects.
- A description of mapping rules, exclusions and their supporting software-engineering literature.

The master mapping file should contain the following fields:

| Field | Description |
|---|---|
| Dataset | Benchmark family |
| Metric_Name | Original metric name |
| Metric_Definition | Meaning of the metric |
| Risk_View | Assigned software-risk view |
| Risk_Orientation | +1, -1, 0 or N/A |
| Risk_Eligible | Whether the metric contributes directional evidence |
| Graph_Eligible | Whether the metric contributes to neighbourhood construction |
| Mapping_Rationale | Justification for the assigned view |
| Orientation_Rationale | Justification for the risk orientation or its absence |
| References | Supporting publications or metric documentation |

The foundational measurement domains draw on Chidamber and Kemerer (1994), Kamei et al. (2012), Bird et al. (2011), and Zimmermann and Nagappan (2008), as cited in Section III-C. These references motivate the domains. They do not by themselves establish the orientation of every individual metric. The metric-specific rationale must be documented separately and agree with the executed implementation.

## Full MURSA implementation

The standalone source file is `MURSA.py`. It contains the complete finalized Algorithm 1 and be usable independently of the RQ1–RQ4 experimental runner. The core implementation should be shared by the standalone interface and experimental scripts, avoiding divergent copies of the method.

| Component | Manuscript reference |
|---|---|
| Availability-adaptive view construction | Section III-C, Eqs. (4)–(6) |
| Empirical metric ranks and directional view evidence | Section III-D, Eqs. (7)–(9) |
| Direct multi-view evidence and dependence-aware coupling | Section III-E, Eqs. (10)–(17) |
| Multi-view neighbourhood construction | Section III-F, Eqs. (18)–(21) |
| Continuous graph-based risk refinement | Section III-G, Eqs. (22)–(23) |
| Exact view-level risk attribution | Section III-H, Eqs. (24)–(27) |
| Unsupervised binary decision | Section III-I, Eqs. (28) and (3) |

The implementation should preserve the following properties:

- No target defect labels or labelled source projects are used in risk model construction.
- A metric is assigned to a single semantic view.
- Within-view directional evidence and active-view aggregation follow the manuscript's equal-weight formulation.
- Cross-view reinforcement accounts for dependence and overlapping evidence.
- Neighbourhood construction handles tied distances and degenerate transitions according to Section III-F.
- Continuous refinement preserves bounded project-relative risk scores.
- Refined view contributions sum to the final risk score within numerical tolerance.
- Otsu thresholding operates on the unlabelled score distribution. Identical scores invoke the documented all-non-risky fallback.

The original supplied `MURSA_Final_RQ1_RQ4.py` contained the finalized-design experimental runner and core scoring functions. The scoring functions have been extracted into `MURSA.py`, shared by `run_experiments.py`. The old effort-aware implementation is not included.

## Baseline methods

RQ1 compares MURSA with eight existing unsupervised methods under the common target-project evaluation protocol.

| Method | Category | Reference in the manuscript |
|---|---|---|
| CLA | Metric magnitude and pseudo-labelling | Nam and Kim, 2015 [12] |
| CLAMI | Pseudo-labelling with metric and instance selection | Nam and Kim, 2015 [12] |
| K-means | Clustering | Yang et al., 2024 [14] |
| K-medoids | Clustering | Yang et al., 2024 [14] |
| ManualDown | Size-based ordering | Zhou et al., 2018 [5] |
| MUSDP | Multi-view clustering | Li et al., 2025 [16] |
| TCL | Threshold-based prediction | Kumar et al., 2022 [13] |
| TCLP | Threshold-based prediction | Kumar et al., 2022 [13] |

The `Baseline_Implementations/` directory is intended to contain executable implementations, original implementation provenance, version identifiers, method-specific parameters, preprocessing requirements, random seed schedules and execution instructions. For any method reimplemented from its original publication, the documentation should explain implementation decisions and deviations. Third-party code must retain its applicable attribution and licence notices.

The supplied MURSA runner does **not** execute these eight baselines. It exports MURSA's RQ1 results. Use the baseline orchestration and archive-analysis scripts with the actual baseline implementations and recorded seeds. Do not mix newly executed scores with historical scores as if they came from a single experimental run.

## Experimental protocol

### Default configuration

| Setting | Value |
|---|---|
| Evaluation setting | Independent, transductive unlabelled target project |
| Neighbourhood size | `k = ceil(log(n))`, with natural logarithm |
| Refinement coefficient | `beta = 0.5` |
| Binary threshold | Otsu threshold from final risk scores |
| Performance measures | ROC-AUC and MCC |
| Stochastic baseline repetitions | 30 independent runs |
| Random view partitions | 30 per project |
| Orientation perturbations | 30 per project and nonzero reversal level |
| Module subsampling | 30 repetitions per project, retaining 90% without replacement |

The default parameters are not selected using target defect-label performance. Stochastic performance results are aggregated at project level before the statistical comparisons. MURSA's primary scoring configuration is intended to be deterministic for fixed input and settings.

The supplied experimental runner exposes a base seed of `20261122`, a convergence tolerance of `1e-10`, a maximum of `1000` refinement iterations, a distance chunk size of `256`, and an attribution assertion tolerance of `1e-7`. These are the defaults of the inspected runner, not independently verified settings from the historical experiments. The final release must include the exact configurations and seed schedules used to obtain the archived manuscript results.

### RQ1: Predictive effectiveness

Compute continuous risk scores and binary predictions for every project. Evaluate the nine methods using ROC-AUC and MCC. Retain all stochastic run results, project-level means, win/tie/loss comparisons, full-precision statistical outputs and the final comparison tables.

### RQ2: Component contribution analysis

| Configuration | Description |
|---|---|
| Full MURSA | Complete proposed formulation |
| TwoSidedExtremeness | Replaces predefined directional evidence with two-sided extremeness |
| PooledDirectional | Pools directional evidence without semantic view separation, coupling or refinement |
| DirectViews_c | Uses direct semantic view evidence without coupling or refinement |
| Coupled_b | Uses semantic view evidence and cross-view coupling without graph refinement |
| GraphOnly_refine_c | Refines direct semantic view evidence without coupling |
| RandomPartitionsMean | Mean performance over 30 matched-size random metric partitions with downstream scoring rerun |

Archive all seven configurations, full-precision project-level results, the 810 random-partition runs, seeds, actual assignments, component-isolation contrasts, and statistical outputs. Random partitions preserve metric orientations, view sizes and active-view count as specified by the experimental protocol. Apply Holm correction separately to the full-model ablation comparisons and component-isolation contrasts.

### RQ3: Robustness analysis

| Analysis | Settings |
|---|---|
| Neighbourhood size | `ceil(0.5 log(n))`, `ceil(log(n))`, `ceil(2 log(n))` |
| Refinement strength | `beta = 0, 0.25, 0.5, 0.75, 0.9` |
| View availability | Every nonempty subset of the project's active views |
| Orientation misspecification | Reverse 0%, 10% or 20% of one-sided metric-risk orientations |
| Orientation repetitions | 30 fixed-seed runs at each nonzero reversal level |
| Decision diagnostics | Otsu threshold, predicted-risk proportion, actual defect prevalence and fallback status |
| Runtime analysis | Project-level and component-level execution time |

JIRA's three active views yield seven nonempty subsets per project. Each two-view project yields three nonempty subsets. The design therefore includes 90 reduced-view configurations across the 27 projects, excluding the full-view configuration for each project. Archive all subsets, perturbation identities, seeds, individual results, project-level summaries, corrected statistical comparisons, threshold diagnostics and runtime measurements.

At `beta = 0`, graph refinement is disabled and the score equals the coupled base-risk score. This configuration should agree with `Coupled_b` in RQ2 for identical inputs and settings.

### RQ4: Attribution faithfulness and stability

**Behavioural faithfulness:** Remove one active view at a time, recompute coupling and the fused neighbourhood transition, rerun refinement, and measure the signed change in project-relative risk rank. Compare refined attribution magnitudes with these removal effects. Evaluate dominant-view attribution against the mean non-dominant removal effect and the stricter largest-removal-effect criterion, including the reported chance-level comparison.

**Stability:** Repeat 90% module subsampling without replacement 30 times per project. Rerun MURSA and compare risk rankings and dominant-view assignments on retained modules. Archive all 810 draws, seeds, retained module identifiers, project-level correlations, agreement fractions and repository-level summaries.

The final analysis must document the tie policy for selecting the dominant attribution and evaluating maximum removal effects. The exact decomposition and the empirical faithfulness and stability analyses address different properties and should be reported separately.

The packaged runner records the signed module-view rank effects and the mean-nondominant comparison. The archive-analysis script implements the largest-removal-effect agreement and both nominal and tie-aware chance calculations. Confirm the precise tie policy and reported statistical results before publication.

## Results and statistical analysis

### Main comparative results reported in the manuscript

| Measure | MURSA | Best competing mean |
|---|---:|---:|
| ROC-AUC | **0.77** | 0.72 |
| MCC | **0.32** | 0.25 |

MURSA achieves the best reported project-level ROC-AUC on 21 of 27 projects and the best MCC on 18 of 27 projects. The comparison is restricted to the eight unsupervised baselines.

The component analysis identifies direction-aware evidence and semantic view organisation as the main contributors to predictive performance. Cross-view coupling and graph refinement provide smaller, partially overlapping improvements, particularly for risk ranking. Robustness analysis indicates stable performance near the default parameters and gradual performance reduction when views are removed or metric-risk orientations are misspecified.

The manuscript reports a mean project-level attribution-faithfulness Spearman correlation of 0.529, mean dominant-view agreement of 83.5% against the mean non-dominant removal effect, and 79.5% under the stricter largest-removal-effect criterion. Under 90% subsampling, mean dominant-view agreement is 98.1% and mean risk-ranking Spearman correlation is 0.9989. These are the reported manuscript values, not newly computed results from this README.

### Statistical procedures

- Use project-level performance values as the statistical observations, not individual stochastic runs or modules as independent projects.
- Use the Friedman test for overall comparisons and paired Wilcoxon signed-rank tests for appropriate follow-up comparisons.
- Apply Holm–Bonferroni correction within the documented comparison families.
- Report Vargha–Delaney A12 effect sizes, their comparison direction and magnitude conventions, and Kendall's W for the RQ2 Friedman analyses.
- Retain unrounded data, raw and adjusted p-values, test settings, tie and zero-difference handling, and the scripts that generate the reported tables.

The final RQ1 values are the manuscript's performance reference. Recomputed results should be checked against the genuine archived outputs at their recorded precision. Any discrepancy must be investigated and documented, not silently overwritten or adjusted to match a target value.

### Archived result files

The supplied result workbooks are included at the following archive locations:

| Research question | Workbook |
|---|---|
| RQ1 | `Results/Archived/RQ1/RQ1_Compare_UDP.xlsx` |
| RQ2 | `Results/Archived/RQ2/03_RQ2_Component_Validity_UPDATED.xlsx` |
| RQ3 | `Results/Archived/RQ3/RQ3_Robustness.xlsx` |
| RQ4 | `Results/Archived/RQ4/05_RQ4_Attribution_Validity.xlsx` |

Preserve archived manuscript results separately from new execution outputs. Supplement the workbooks with machine-readable project and run-level records, full module-risk scores, binary predictions, view attributions, and stable module identifiers. Each result file should have a data dictionary and a documented generating script. Workbook contents must be audited before release.

## Repository structure

| Location | Contents |
|---|---|
| `MURSA.py` | Standalone scoring core and feature-only API |
| `run_experiments.py` | RQ1 MURSA, RQ2, RQ3 and RQ4 experiments |
| `Datasets/` | Four empty dataset-family directories |
| `Metric_Mapping/` | Metric definitions, mapping audit and approval requirements |
| `Baseline_Implementations/` | Separate directories for each of eight baseline sources (pending) |
| `prepare_data.py` | Cleaned input and mapping export |
| `score_unlabelled.py` | Feature-only CSV scoring |
| `run_baselines.py` | Baseline orchestrator requiring original implementations |
| `Statistical_Analysis/` | Archive and fresh result analysis |
| `Results/Archived/` | Supplied, unchanged workbooks, pending provenance verification |
| `Tables_and_Figures/Archived/` | Supplied figure files and historical generation scripts |
| `Documentation/` | Release blockers and provenance |
| `tests/` | Small synthetic smoke tests (not empirical results) |

## Installation and execution

Run from the repository root using Python 3.13.5. `requirements.txt` pins the versions in the assembly test environment, not the unverified original experimental environment. The original manuscript reports Windows 11, AMD Ryzen 9 9950X and 64 GB RAM. Install dependencies using `python -m pip install -r requirements.txt`.

1. Place the exact 27 benchmark project files in `Datasets/JIRA`, `Datasets/ReLink`, `Datasets/PROMISE` and `Datasets/AEEEM`. Do not put result files or documentation spreadsheets in these folders.
2. Run `python prepare_data.py` to export cleaned feature matrices, separate evaluation labels, and candidate mapping records. Review the mapping output against the approved study mapping. An active-view mismatch is a release blocker, not a reason to change the reported results.
3. Run `python run_experiments.py --root Datasets --out Results/Fresh` to execute the supplied-design MURSA experiments. This is a provisional rerun using the source's mapping rules until the original mapping has been verified.
4. To run a single unlabeled project, use `python score_unlabelled.py --metrics path/to/metrics.csv --mapping path/to/approved_mapping.csv --out scores.csv`. The metric CSV must contain `module_id` followed by finite, nonconstant numeric features. The mapping CSV must contain `metric`, `view`, `orientation`, `graph_metric`, and `direct_risk_metric`.
5. To run individual RQs, use the same experiment command with `--run_rq2 0`, `--run_rq3 0`, and `--run_rq4 0` for the analyses you wish to skip. RQ1 always computes MURSA scores. Use distinct output directories for separate runs.
6. After adding the original baseline code and seed configuration, run `python run_baselines.py`. It refuses to proceed without all eight adapters.
7. Run `python Statistical_Analysis/analyse_archives.py` to analyse the supplied historical workbooks. It does not rerun predictors and does not establish provenance.
8. Run `python Statistical_Analysis/analyse_fresh.py` after a complete fresh run for project-level statistical summaries and fresh figures.
9. Run `python -m unittest discover -s tests` for the included synthetic checks.
10. Run `python run_all.py --mursa-only` for a provisional MURSA-only pipeline. After supplying the original baseline implementations and configuration, use `python run_all.py` for the full workflow. Do not reuse an output directory containing results from a different run.

## Release verification

See [release status](Documentation/RELEASE_STATUS.md) for blockers and [source changes](Documentation/SOURCE_CHANGES.md) for modifications relative to the supplied runner. Do not publish as a verified replication package until all release blockers are resolved. The final manuscript values remain the comparison reference. New measurements are stored separately, never adjusted to reproduce reported values.

## Citation

Dipender Singh and Sandeep Kumar, *Direction-Aware Multi-View Learning for Unsupervised Software Module Risk Assessment* (manuscript). Add publication venue, DOI and archival version when assigned. Third-party code and datasets retain their original terms. The authors must select and approve a software licence before public distribution.
