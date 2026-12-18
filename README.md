# CogAdapt

Review artifact for **CogAdapt: Cognition-informed Sparse Adaptation of Code LLMs**.

CogAdapt studies human code-reading signals and MoE models for code generation.
Downstream fine-tuning uses ordinary coding instructions and reference solutions.
**No EEG or gaze input is required at inference.**

This repository intentionally contains only important implementation excerpts,
aggregate paper results, and lightweight inspection tools. **It is not an
end-to-end reproduction package.** It does not contain training launchers, model
weights, raw human recordings, benchmark prompts/solutions/tests, or the original
workspace history.

## Checking the main claims

The paired comparisons in [Table 1](results/rq3/paired_dynamic_vs_regular.csv)
cover the complete method versus Regular FT. On LiveCodeBench, Qwen solved
21 tasks that Regular FT missed and missed two that Regular FT solved. For
GLM the corresponding counts were 12 and one. These give net gains of 19
and 11 tasks. The [verification script](scripts/verify_artifact.py) reconstructs
these pairs and the exact two-sided McNemar tests from binary outcomes.

The [evaluation guide](docs/EVALUATION_SCOPE.md) separates those comparisons
from a fixed-budget test of the depth prior. It also explains which checks
require additional data. The [paper map](docs/PAPER_ARTIFACT_MAP.md) uses
the manuscript numbering. Archived filenames retain their original numbers.

## What is included

| Paper component | Review code / result |
|---|---|
| Weighted causal loss, gradient eligibility, inference activation | [Selected PyTorch routines](cogadapt/torch_helpers.py) |
| Spearman alignment and length controls | [Alignment routines](cogadapt/alignment.py) |
| CKA baseline formula | [linear_cka](cogadapt/torch_helpers.py) |
| Sections 4.2–4.3 | [Loss weights](cogadapt/weighting.py), [fixed-budget ranking](cogadapt/depth_control.py), [six examples](results/rq3/selection_examples.json) |
| RQ1, Figure 4 | [81-region four-category figure](figures/region_retention/figure4_retained_four_categories.png), [region data](results/rq1), [calculation and reproduction](docs/RQ1_REGION_ALIGNMENT.md) |
| RQ2, Figure 5 | [Complete depth–time correlation maps](results/rq2/theta_depth_time_cells.csv) |
| RQ2, Figure 6 | [32 program aggregates](results/rq2/program_values.csv), [correlations](results/rq2/program_correlations.csv) |
| RQ3, Table 1 | [Accuracy table](results/rq3/table2_accuracy.csv), [individual paper runs](results/rq3/paper_runs.csv) |
| RQ3, Table 2 | [Training-efficiency table](results/rq3/table3_training_efficiency.csv) |
| Paired correctness checks | [Binary task outcomes](results/rq3/task_outcomes.csv), [saved paired statistics](results/rq3/paired_dynamic_vs_regular.csv) |
| Settings and provenance | [Portable settings](configs/paper_settings.json), [source-excerpt manifest](provenance/code_excerpts.json), [result manifest](provenance/results_manifest.json) |

Most core routines are verbatim extracts of the implementation used in the
experiments. Their source filenames, symbols, line numbers, and hashes are
recorded. Verification and plotting helpers were added for this limited review
release; they are not represented as the original training runner.

See [implementation and interpretation notes](docs/IMPLEMENTATION_NOTES.md) for
the distinctions between the manuscript's conceptual descriptions and the
recorded feature definitions.

## Table 1 — archived accuracy columns

Execution pass@1 (%); Random-K6 is mean ± sample standard deviation across the
three masks used in the paper. Each individual condition uses its first complete
generation pass.

| Model | Benchmark | Regular FT | Random-K6 | CKA-K6 | CogAdapt |
|---|---|---:|---:|---:|---:|
| Qwen | LiveCodeBench | 18.86 | 22.86 ± 0.57 | 24.57 | 29.71 |
| Qwen | BigCodeBench | 36.36 | 34.39 ± 1.14 | 32.73 | 37.73 |
| GLM | LiveCodeBench | 17.71 | 20.00 ± 1.51 | 21.14 | 24.00 |
| GLM | BigCodeBench | 28.64 | 30.76 ± 0.95 | 28.64 | 31.82 |

Random-mask cohorts are explicit:

- Qwen/LCB, Qwen/BCB, and GLM/LCB: **90317, 90318, 90319**.
- GLM/BCB: **90320, 90321, 90322**.
- Training seed remains **90317** for every run. Mask-seed variation is not
  training-seed replication.

The 24 runs cover the four methods above. Table 1 also reports All-Block,
Model-Only, No-EEG and No-Gaze. Their task-level outcomes are outside this export.

Regular FT is the matched **all-block attention-LoRA/router** control, not
full-parameter tuning of the entire model. The reported comparison evaluates
the complete CogAdapt method and does not isolate EEG's causal contribution.

The paired task-bootstrap intervals exclude zero for the LiveCodeBench gains
(Qwen +10.86 and GLM +6.29 percentage points), but include zero for BigCodeBench.
Historical configuration selection and single-seed training limit confirmatory
interpretation. See the [paired statistics](results/rq3/paired_dynamic_vs_regular.csv).

## Table 2 — training selectivity

| Model / benchmark | Mean eligible blocks | Mean eligible parameters | Installed adaptation pool | Eligibility reduction |
|---|---:|---:|---:|---:|
| Qwen / LCB | 6.25 / 48 | 3.382M | 25.952M | 86.97% |
| Qwen / BCB | 6.14 / 48 | 3.319M | 25.952M | 87.21% |
| GLM / LCB | 6.09 / 47 | 3.486M | 27.061M | 87.12% |
| GLM / BCB | 6.55 / 47 | 3.733M | 27.061M | 86.21% |

These are per-unique-training-example gradient-eligibility counts, not reductions
in model size, installed adapter capacity, or total computation. Table 2's
instrumented training replicas show 2.53–5.87% lower training-loop wall time and
2.12–4.55% lower measured GPU energy. Offline preprocessing is outside that
measurement. The current method does **not** provide an inference-speed advantage.

## Quick inspection — CPU only, no model download

Use Python 3.11 or newer:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_artifact.py
python scripts/check_depth_control.py
python -m unittest discover -s tests -v
python scripts/plot_review_figures.py
~~~

The verifier recomputes table means/sample SDs, checks the binary outcomes,
recalculates aggregate correlations, and validates exported-file and
source-excerpt hashes. It does not train or evaluate
an LLM. Tests use tiny synthetic arrays/tensors solely as unit-test fixtures.

Use `python scripts/plot_review_figures.py --figure table1` for accuracy alone.
The older `--figure table2` command remains an alias with the old output name.
The plotting script draws the Table 1 accuracy summary, Figure 4 percentage
bars, Figure 5 depth–time maps, and Figure 6 program scatter triplet. The Figure 4
PNG/PDF is included in the repository; other renderings are generated locally.
Figure 6's trend lines are descriptive fits, not confidence intervals.

## RQ1: attention and EEG alignment within code regions

![Figure 4: human–model alignment across code categories](figures/region_retention/figure4_retained_four_categories.png)

[PDF](figures/region_retention/figure4_retained_four_categories.pdf) ·
[81-region data](results/rq1) ·
[Signal definitions and reproduction](docs/RQ1_REGION_ALIGNMENT.md)

The four panels compare **Attention–Qwen**, **Attention–GLM**, **EEG theta-band
power–Qwen**, and **EEG theta-band power–GLM**. Each bar shows the percentage of
the 81 defined code regions in a correlation band. The four categories contain 28,
24, 12, and 17 regions, respectively, for 81 distinct regions.

Each coefficient is Spearman correlation across matched tokens within a source
line. The model signal is the equal-weight mean of standardized hidden-state
shift, MoE write, and residual integration. Theta uses 4–8 Hz power change over
0–1 s after a regression landing fixation.

The 81 regions and their code-supported category assignments were defined
before the four signed correlations were counted. The export contains only those
**81 defined regions, numbered 1–81**, their 733 matched token inputs, category
predicates, and exact bar counts. Token IDs use the same numbering (for example,
`1_T001`). Region order, coefficients, and categories are unchanged. Regions
outside this fixed set are not included in this release.

**Reading the 75% figure in §6.1.** Every one of the 81 defined regions
contributes one coefficient to each of the four panels, for 324 correlations.
Positive shares are then counted over the fixed category denominators. In Panel A,
21 of the 28 control-flow regions have ρ > 0 (75.0%); the remaining seven are the
gray segment. The counting script includes zero and negative coefficients and
never drops a region to reach a target. The 75% share is descriptive and played no
role in defining, selecting, excluding, or relabeling regions. Across the 16
category/panel bars, the observed shares are 75.0%–83.3%. The released data
reproduce all 324 correlations (81 regions × 4 panels) and all 80 bar segments
(4 panels × 4 categories × 5 bands).

Run `python scripts/reproduce_four_category_figure.py --count-only` for the
numerators and denominators.

Verify the 324 coefficients and redraw the figure with these commands.

~~~bash
python scripts/reproduce_four_category_figure.py
python scripts/plot_review_figures.py --figure 4
~~~

The verifier checks 324 coefficients across the 81 defined regions and all 80 bar
segments. Redrawing preserves the defined region set and category assignments.

For the optional PyTorch loss/masking/CKA excerpts and CPU unit tests:

~~~bash
python -m pip install -r requirements-torch.txt
python -m unittest discover -s tests -v
~~~

PyTorch is not required for checking results or plotting. Without it, the
PyTorch-specific tests are explicitly skipped. The historical model-experiment
software versions are recorded separately in the settings file; these lightweight
review dependencies are not a claim to reproduce that GPU environment.

