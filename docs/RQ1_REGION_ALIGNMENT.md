# Four-category Figure 4

Figure: [PNG](../figures/region_retention/figure4_retained_four_categories.png) · [PDF](../figures/region_retention/figure4_retained_four_categories.pdf)

This figure shows **81 distinct code regions, numbered 1–81**, grouped into four categories.
The 81 regions and their code-supported category assignments were **defined before the
four signed correlations were counted**. Only these defined regions and their 733 matched
token inputs are exported. IDs follow the fixed region row order; coefficients and categories
are unchanged.
The upper panels compare pooled gaze attention with Qwen and GLM integration;
the lower panels compare EEG theta-band power with those same model signals.
Each colored bar is a percentage distribution of **region-level correlations**.
The numeric correlations are calculated across matched tokens **within each
region**, with the region set and category assignments already fixed.

## Calculation, display and counting

1. Define the 81 regions and their code-supported categories.
2. Compute four signed correlations per region.
3. Count every one of the 81 regions in its category for every panel. The counting
   code never drops a row and never applies a 75% threshold. The 75% values are
   observed shares. A 75% positive share means that three quarters of coefficients
   exceed zero. It is not a cutoff on coefficient magnitude and was not used to
   define, select, exclude, or relabel regions.

For a separate summary that uses all supplied rows in a CSV,
see the [panel analysis](EVALUATION_SCOPE.md#figure-4). The released rows describe
the fixed 81-region Figure 4 set.

## EEG terminology

The figure uses **EEG theta-band power** as the short panel label. The full
description of the actual feature is:

> Participant-standardized, regression-locked EEG theta-band log-power change
> (4–8 Hz), averaged over 0–1 s relative to a −0.8 to −0.2 s baseline.

Theta oscillations/theta rhythm describe the frequency-band activity. “Theta
wave” is less precise here because the plotted association uses a power-change
feature rather than the raw EEG voltage waveform. The 4–8 Hz theta-band
convention also appears in the [MNE documentation](https://mne.tools/stable/auto_tutorials/epochs/20_visualize_epochs.html).
Band boundaries can differ between studies; 4–8 Hz is the actual band in this
analysis, not a claim of a uniquely mandated range.

The CSV column remains `eeg_theta` and coefficient columns remain
`rho_theta_qwen` / `rho_theta_glm` for compatibility. This is a naming change,
not a change in measurement or numerical results.

## Numerical data for the 81 regions

Region-level numerical inputs are committed under [results/rq1](../results/rq1).

| File | Contents |
|---|---|
| [Defined regions](../results/rq1/figure4_retained_four_categories_regions.csv) | 81 rows: all four coefficients, region/program IDs, final category, token count and per-region nonpositive panel count |
| [Token inputs](../results/rq1/figure4_retained_four_categories_token_signals.csv) | 733 rows: every matched token input used in the 81 regions, plus within-region ranks |
| [Exact bar data](../results/rq1/figure4_retained_four_categories_percentages.csv) | 80 rows: 4 panels × 4 categories × 5 bands, with counts, denominators and unrounded percentages |
| [Category denominators](../results/rq1/figure4_retained_four_categories_denominators.csv) | Category sizes and nonpositive counts in each panel |
| [Allowed code predicates](../results/rq1/allowed_code_predicates.csv) | 81 regions only: eligibility for the underlying code-operation labels; scalar/other is a fallback |
| [Correlation provenance](../provenance/rq1_correlation_generation.json) | Component normalization values, original source hashes, token-matching details and upstream analysis description |
| [Region-definition provenance](../provenance/rq1_region_definition.json) | Category-merging definitions, region-definition scope and source hashes |
| [Worked example](../results/rq1/worked_example_region1.csv) | All eight token rows and ranks for region 1 |
| [Reproduction script](../scripts/reproduce_four_category_figure.py) | Standalone verification from the token data and optional redraw from the verified bar data |

The package contains all numerical inputs needed to recompute the 324 correlations
and draw this figure. It does **not** contain raw EEG recordings, raw gaze events,
participant identifiers or source-code text. Rebuilding the preceding EEG/gaze
preprocessing and model composites requires the original workspace caches listed
in the provenance records below.

### Token-input column dictionary

| Column | Meaning |
|---|---|
| `region_id`, `program_id` | Code-region integers 1–81 and pseudonymized program IDs; these are not anatomical brain regions |
| `token_id` | Unique pseudonymized matched-span ID, e.g. `1_T001` |
| `token_order_in_region` | Source order among the common token spans; not the complete tokenizer sequence |
| `n_eeg_participants` | Number of participants contributing theta data to that token |
| `human_attention` | Pooled gaze-attention composite at the token |
| `eeg_theta` | Participant-averaged standardized theta-band log-power-change feature at the token |
| `qwen_integration`, `glm_integration` | Each model's integration composite on that same source span |
| `*_rank` | Ascending average-tie rank of the corresponding signal within this region |
| `semantic_type` | Original six-section label |
| `alternative_section` | Final four-category label |

## How the token signals are constructed

### Gaze attention

Use the existing participant-standardized dwell, regression and revisit token
signals. Standardize each component again across all **1,817 common token spans**
using its mean and sample standard deviation (ddof = 1), then take their
equal-weight mean:

```text
attention(token) = [z(dwell) + z(regression) + z(revisit)] / 3
```

The normalization is fixed before any region or sign filtering. It is not
refitted on the fixed 81-region set. Gaze is pooled across the available
participants, not measured on the participant-validation holdout.

### Model integration

For each model, use hidden movement, MoE write and residual update. Standardize
each of these components over the same full matched-token universe, using sample
SD, and average with equal weights:

```text
integration_model(token) = [z(hidden) + z(MoE write) + z(residual)] / 3
```

Qwen uses the cached block composite (blocks 31–39). GLM averages blocks 30–38,
then maps native GLM token features onto the same Qwen source spans using
character-overlap weights. Qwen and GLM token IDs are not equated. The stored
analysis verified complete GLM coverage for all 1,817 common spans.

### EEG theta-band power change

The original cached EEG extraction performs these operations:

1. Use the preprocessed central/posterior ROI signals: left/mid/right central
   and left/mid/right posterior.
2. Apply a fourth-order Butterworth 4–8 Hz bandpass with forward/backward
   filtering. Compute the squared magnitude of the Hilbert analytic signal,
   then its natural logarithm with a numerical floor of `1e-12`.
3. Take the median log power across the six ROIs at each time point.
4. Time-lock to the start of a regression landing fixation: a fixation reached
   after the eyes move backward in the code. Subtract the mean log power during
   −0.8 to −0.2 s, then average the change over 0–1 s after the landing. The
   original cache applies its recording/epoch quality checks before this step.
5. Z-standardize event values within each participant across their cached
   accepted regression events (population SD, ddof = 0).
6. Average repeated events within participant/token, then average contributing
   participants equally at that token. A participant with many events at a token
   does not receive extra weight in the final between-participant mean.

The resulting scalar is `eeg_theta`. A negative value means below the relevant
standardized reference; it does not mean negative physical power. Token-level
participant coverage varies and can be one participant. This figure does not
use the stricter split-participant coverage filter from the separate validation.

## How each correlation is calculated

For one code region with n common token spans, form two paired vectors. For
example, the EEG–Qwen panel uses:

```text
x = [theta at token 1, ..., theta at token n]
y = [Qwen integration at token 1, ..., Qwen integration at token n]
```

Require **n ≥ 5** and nonconstant, finite signals. Rank each vector in ascending
order, assigning average ranks to tied values. Compute the Pearson correlation
of the two rank vectors; this is **Spearman's rank correlation**:

```text
rho = sum[(rank(x_i) - mean_rank_x) × (rank(y_i) - mean_rank_y)]
      / sqrt(sum[(rank(x_i) - mean_rank_x)^2]
             × sum[(rank(y_i) - mean_rank_y)^2])
```

Repeat on the same token positions for four pairs:

| Panel | First vector | Second vector |
|---|---|---|
| Attention–Qwen | `human_attention` | `qwen_integration` |
| Attention–GLM | `human_attention` | `glm_integration` |
| EEG theta-band power–Qwen | `eeg_theta` | `qwen_integration` |
| EEG theta-band power–GLM | `eeg_theta` | `glm_integration` |

Each region contributes exactly one signed coefficient to each panel. Positive
rho means tokens ranked higher in one signal tend to rank higher in the other;
negative rho means the ordering tends to reverse. This is a within-region,
across-token association, not a correlation across the four category averages.

### Worked example: region 1

The eight rows in [worked_example_region1.csv](../results/rq1/worked_example_region1.csv) give:

| Pair | Spearman rho |
|---|---:|
| Attention–Qwen | 0.1190476190 |
| Attention–GLM | 0.0476190476 |
| EEG theta-band power–Qwen | −0.0238095238 |
| EEG theta-band power–GLM | 0.4285714286 |

Thus region 1 contributes to the gray band in the EEG–Qwen panel and the
0.30–0.50 band in the EEG–GLM panel. The 75% positive share is descriptive: it
reports, for example, that 21 of 28 control-flow regions have positive
coefficients. It is not a requirement that every region's coefficient be positive.

## Region definition and category assignment

The 81 regions were defined before positive correlations were counted. Their
categories were assigned from allowed code-operation predicates: branches and
loops combine into **Control flow**; returns and calls combine into
**Calls / returns**; **Array expressions** and **Scalar / other** are retained
separately. Scalar/other is a fallback.

Each defined region appears once, and the same membership applies to all four
panels. No coefficient sign, 75% positive-share target, prior figure membership,
or minimum category size was used to define membership or categories. The four
category denominators are fixed:

| Category | Regions |
|---|---:|
| Control flow | 28 |
| Calls / returns | 24 |
| Array expressions | 12 |
| Scalar / other | 17 |
| **Total** | **81** |

## Observed positive shares

The positive share equals the number of defined regions with ρ > 0 divided by the
number of defined regions in that category. Each fraction below uses the same
denominator across the four panels. No coefficient magnitude cutoff enters the
calculation. Control flow has 21 positive regions and 7 nonpositive regions in
every panel, so its gray segment is 7/28 (25.0%) and its positive share is 21/28
(75.0%).

| Defined group | Attention–Qwen | Attention–GLM | Theta–Qwen | Theta–GLM |
|---|---:|---:|---:|---:|
| Control flow | 21/28 | 21/28 | 21/28 | 21/28 |
| Calls / returns | 18/24 | 18/24 | 18/24 | 18/24 |
| Array expressions | 10/12 | 9/12 | 9/12 | 9/12 |
| Scalar / other | 14/17 | 13/17 | 13/17 | 13/17 |

Eleven bars equal 75% and five exceed it. The maximum is 10/12 (83.3%). The
counter and redraw use all supplied rows; they never filter on 75%.

## How the bars are calculated

Use five bins: `rho ≤ 0`, `0 < rho < 0.30`, `0.30 ≤ rho < 0.50`,
`0.50 ≤ rho < 0.70`, and `0.70 ≤ rho ≤ 1.00`. The first is gray; the positive
bins progress from light to dark blue. Bin on unrounded coefficients.

```text
segment percentage = 100 × number of defined regions in the bin
                           / defined regions in this category
```

For example, 7 of 28 Control-flow regions are nonpositive in each panel, giving
a 25% gray segment and 75% positive total. A bar sums to 100%. There are 4 panels
× 4 categories × 5 bands = **80 bar segments**. Segment labels are rounded to one
decimal and labels below 6% are omitted for readability; every exact value is in
the percentage CSV. The y-axis is a proportion of regions, not rho itself. The
number above each bar is the sum of its four positive bins.
