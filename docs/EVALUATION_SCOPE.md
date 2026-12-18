# What the released data can establish

Run these commands from the repository root after installing the review dependencies.
The scripts use saved values and require no model download.

## Table 1 and Table 2

`python scripts/verify_artifact.py` joins [binary outcomes](../results/rq3/task_outcomes.csv)
by task ID within each model and benchmark. A win is a task solved only by
CogAdapt. A loss is a task solved only by Regular FT. The pass@1 difference
in percentage points is 100 × (wins − losses) / tasks.

| Setting | Tasks | Wins | Losses | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Qwen LiveCodeBench | 175 | 21 | 2 | +10.86 | [5.71, 16.00] |
| GLM LiveCodeBench | 175 | 12 | 1 | +6.29 | [2.29, 10.29] |
| Qwen BigCodeBench | 220 | 14 | 11 | +1.36 | [−3.18, 5.91] |
| GLM BigCodeBench | 220 | 29 | 22 | +3.18 | [−3.18, 9.55] |

The verifier recomputes two-sided exact McNemar p-values. The [saved intervals
and adjusted q-values](../results/rq3/paired_dynamic_vs_regular.csv) describe
task resampling at training seed 90317 and the original 20-test correction
family, respectively. Four exported comparisons cannot reconstruct that family.
The LiveCodeBench intervals exclude zero. Both BigCodeBench intervals include
zero. Random-K6 uses three masks at one training seed.

Regular FT updates attention LoRA and router gates across the candidate blocks,
retaining target similarity and repeated exposure. All-Block also retains the
human-derived loss weights. The latter is the paper's control for selective
adaptation under the same loss. Its per-task outputs are outside this archive.

Table 2 counts parameters eligible for gradients on one example. The union of
eligible blocks across eight microsteps can be larger. Every backbone block
executes. Training time and energy exclude offline preparation.

## Depth prior

`python scripts/check_depth_control.py` compares the two rankings on the
[six saved examples](../results/rq3/selection_examples.json). For each one it
reproduces the archived mask, then ranks the same standardized model signals
without the depth bonuses or mandatory late block. Both arms use the same
difficulty and number of blocks. For example, the Qwen six-block case exchanges
block 40 for block 44 when the prior is removed.

The helper checks selection mechanics. Estimating the effect on pass@1 requires
separately trained checkpoints. Pair the same examples in the same order, fix
task and token weights, and match the block count on every example. For each
inference rule, apply identical prompt masks to the two checkpoints. Subtract
the score trained without the prior from the score trained with the prior.
Count changed training tasks separately from paired test outcomes. The
follow-up checkpoints and their task outputs are outside the 24 archived runs.
Do not substitute a paper checkpoint for either member of a fresh pair.

## Figure 4

The paper reports positive shares **within each displayed category and panel**.
Run `python scripts/reproduce_four_category_figure.py --count-only` to count
the supplied rows. The [display record](../provenance/rq1_region_selection.json)
applies a 75% target after computing the signed coefficients. The counter
reports any observed share, including values below 75%.

### Checking the original denominators

The historical export contains 245 candidates. Of these, 183 have at least
five matched tokens and four estimable correlations. Of those 183, 135 have
positive coefficients in at least two panels. The export records another 54
exclusions under the display constraints, leaving 81 displayed regions.
The fraction 135/183 answers a question across panels. Each panel separately
has its own positive count.

Use a clone with the original Git history to check these counts. The following
commands read two files from the archived commit into a temporary directory.
They leave the current exports unchanged. The audit checks both file hashes
against the historical manifest, recomputes 732 signed coefficients, checks
the exclusion reasons and compares all 81 displayed records after renumbering.
It reads the original membership flags without rerunning the optimization.

```bash
revision=fa04a036df1773e97ed8aea24f17188da065d7a9
prefix=results/rq1/figure4_retained_four_categories_all
workdir=$(mktemp -d)
git show "$revision:${prefix}_regions.csv" > "$workdir/regions.csv"
git show "$revision:${prefix}_token_signals.csv" > "$workdir/tokens.csv"
python scripts/audit_figure4.py "$workdir/regions.csv" --tokens "$workdir/tokens.csv"
python scripts/summarize_regions.py "$workdir/regions.csv"
```

See [signal definitions and category assignments](RQ1_REGION_ALIGNMENT.md).

To check the summary calculation on the **displayed subset only**, run

```bash
python scripts/summarize_regions.py results/rq1/figure4_retained_four_categories_regions.csv
```

For a full-region analysis, supply one row per candidate region before any
sign-based exclusion or category assignment. Required columns are `region_id`,
`program_id`, `n_common_tokens`, `rho_gaze_qwen`, `rho_gaze_glm`,
`rho_theta_qwen` and `rho_theta_glm`. Record undefined correlations as missing.
The script requires at least five common tokens and four finite coefficients.
It retains zero and negative values. It reports positive counts, denominators,
shares and signed medians for each panel. Pointwise percentile intervals use
2,000 resamples of whole programs by default. These intervals cannot undo
upstream selection. The complete candidate file is outside this export.

## Planned validation

The following comparisons require additional runs or additional source data.

- Evaluate unadapted checkpoints with identical prompts, decoding and execution
  settings. Tune each method on development data with equal budgets, freeze
  the settings and repeat the main comparisons over at least three matched
  training seeds. Report each seed, mean, standard deviation and paired task intervals.
- With masks fixed, replace EEG weighting with length or structural complexity
  and replace gaze weighting with syntax or hotspot rules, separately and jointly.
  Compare allocation rules at the same distribution of block counts. Include
  periodically resampled layers as a control for changing the active blocks.
- Check the full-region summaries by length and complexity strata and report
  multiplicity controls for the depth maps.
- Test transfer on matched Java and Python tasks and evaluate a third routing
  architecture with the selection rule fixed before testing.
