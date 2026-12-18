# Implementation and interpretation notes

This release documents the definitions used in the experiments. The full preprocessing, extraction, training, and
evaluation runners are not included.

## Task and token weights in Section 4.2

[Weighting routines](../cogadapt/weighting.py) consume precomputed scores.
The ridge model learns the relation between eight code features and mean
theta activity on Java programs. For each unique training example, standardize
the prediction using training statistics and clip it to [−2.5, 2.5] before
passing it to `task_weights`. Multiply target similarity by
`clip(exp(0.8 e), 0.4, 2)` and normalize to mean one before repetition.
The clip limits apply to the multiplier before normalization.

For gaze, average participant-standardized dwell, backward regression and
revisit values. Shrink the category mean by `n / (n + 50)` for n observations
and standardize across categories. The released mapper uses token pieces and
category labels, including identifiers and operators. It does not align Java
and Python AST nodes one-to-one. Missing categories receive score a = 0.
Multiply `clip(exp(0.45 a), 0.65, 1.5)` by 1.35 on hotspot lines, then normalize
within each completion. Prompt labels are ignored. The category fitting data
and EEG predictor fitting code are outside the export.

## Ranking in Section 4.3

For each task, average responses over up to 16 sampled positions and
standardize each metric across blocks. The score is
`0.15 C + 0.25 J + 0.20 (H + W + I) + p`. C measures expert-choice confidence,
J measures expert-set change, H measures relative hidden-state change, W
measures relative MoE output size and I measures cosine similarity of the
MoE output to the block update. Figure 5 motivated a manually specified depth
preference. The coefficients, thresholds and bonuses are design choices.
The signed map cells remain available in [the complete export](../results/rq2/theta_depth_time_cells.csv).

The [Qwen](../cogadapt/selection_qwen.py) and [GLM](../cogadapt/selection_glm.py)
excerpts specify the bonuses and required late block. Use the paper's
`hard_blocks=10` override for both models. The Qwen excerpt defaults to eight.
The [control](../cogadapt/depth_control.py) passes ten explicitly and holds
the supplied difficulty fixed. See [the paired protocol](EVALUATION_SCOPE.md#depth-prior).

## Gradient masking and forward masking in Sections 4.4–4.5

During SFT, `_mask_trainable` changes requires_grad on attention LoRA and original
router gate parameters. Expert weights remain frozen. Nonselected learned states
are not switched off in that training forward pass.

$$
g_b=\frac1{8}\sum_{i\in\text{accumulation window}}
\mathbf1[b\in M_i]\nabla_{\phi_b}\mathcal L_i.
$$

The optimizer can update the union of example masks across the accumulation
window. This expression describes gradient eligibility, not the complete
stateful AdamW update. Both dynamic and Regular FT install attention adapters
throughout their candidate block pools.

At inference, `_activate_blocks` sets selected LoRA scaling on, others off, and
restores nonselected routers to base weights. This training/inference asymmetry
is retained in the released code. Neither routine skips transformer blocks.

## Feature names are not interchangeable across analyses

| Context | What the saved quantity means |
|---|---|
| Qwen RQ1 and Figure 5 “hidden-state shift” | A frozen composite of adjacent-token hidden displacement and cosine-distance metrics |
| GLM RQ1/Figure 5 hidden-state shift | Adjacent output-state distance divided by the mean output-state norm |
| Figure 6 Qwen block 41 | One scalar: adjacent-token hidden cosine distance, not the composite |
| RQ1 region Integration | Mean of hidden, MoE-write, and residual components standardized over all 1,817 matched tokens |

Region Integration is a composite, not one raw activation.

Qwen RQ1/Figure 5 uses multi-metric composites; GLM uses its native scalar
features. Their conceptual roles are comparable, but their formulas are not
identical. Qwen local blocks 31–39 correspond to GLM 30–38 for the region analysis;
the replaced historical token/event summaries used block 31.

## Statistical scope

- RQ1 uses within-region Spearman correlations across matched tokens. The 81
  regions and their code-supported category assignments were defined before the
  four signed correlations were counted; only these regions, numbered 1–81, are
  exported. Positive shares, including 21/28 = 75% for control flow in each
  panel, are descriptive. No coefficient sign, 75% target, or minimum category
  size was used to define or filter the region set.
- Regions share programs and participants. Pooled token inputs allow numerical
  verification, but do not provide independent participant-level replication.
- See [RQ1 data and methods](RQ1_REGION_ALIGNMENT.md) for the exact region
  definition, signal definitions, normalization, denominators, and reproduction
  commands.
- Figure 5 removes linear code-size effects from original-valued model and theta
  vectors before calculating Spearman correlation on residuals. It does not
  residualize ranks. Every positive, inverse, and unavailable cell is retained.
- Figure 6's block 41 was selected exploratorily across Qwen blocks for that
  metric. Its large association is not a held-out optimal-block confirmation.
- The RQ2 router difficulty is an out-of-fold reading-time prediction, not a
  direct EEG measurement.
- Table 1 uses exactly the paper's three Random-K6 masks per setting. These are
  listed in the settings and per-run tables; this is not a full search archive.
- Table 2's reduction is per-example gradient eligibility, not model-size or
  backbone-FLOP reduction. Training costs come from instrumented replicas and
  exclude the offline human-data and sensitivity stages.
- The saved paired q-values retain the original 20-comparison family. They are
  not recomputed as a four-comparison family for this release.
- Single-seed training and historical configuration selection limit causal and
  confirmatory claims. The BigCodeBench dynamic-versus-FT confidence intervals
  include zero. No EEG or gaze is an inference input.
