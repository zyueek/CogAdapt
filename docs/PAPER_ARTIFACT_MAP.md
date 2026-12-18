# Paper-to-artifact map

The provenance manifests identify the exact local source file hashes. Source
filenames are retained for traceability, but those full source trees are not
included or required to inspect this release.

| Paper location | Included object | Reproducible from this subset |
|---|---|---|
| Sections 4.2–4.3 | [Weighting](../cogadapt/weighting.py) and [ranking control](../cogadapt/depth_control.py) | Apply supplied priors and compare rankings on six cached examples |
| Sections 4.4–4.5 | [Training and inference routines](../cogadapt/torch_helpers.py) | Inspect loss, gradient eligibility and inference masks |
| RQ1, Figure 4 | 81-region PNG/PDF (regions and categories defined before counting signs), regions numbered 1–81, 733 pooled token inputs and bar counts | Recompute all 324 coefficients and redraw the four-category percentage bars; see [instructions](RQ1_REGION_ALIGNMENT.md) |
| Figure 5 | All 5,700 model/family/block/bin cells, including 36 unavailable GLM cells | Redraw the full maps; upstream metric/theta extraction is excluded |
| Figure 6 | 32 pseudonymized program aggregates | Recompute the three rank correlations and redraw scatter panels |
| Introduction's program difficulty–theta result | Saved Qwen/GLM out-of-fold difficulty aggregates | Recompute 0.717 and 0.511 correlations; not refit the predictors |
| Table 1 | [24 runs](../results/rq3/table2_accuracy.csv) covering Regular FT, CKA-K6, Random-K6 and CogAdapt | Recompute pass@1 and random means/sample SDs; verify paired wins/losses |
| Table 2 | [Four paired training-resource summaries](../results/rq3/table3_training_efficiency.csv) | Recompute eligibility, time, and energy reductions; no new training |
| RQ3 interpretation | Four saved paired contrast rows | Recompute wins, losses and exact McNemar p-values. Inspect saved paired intervals and adjusted q-values |

See [evaluation scope](EVALUATION_SCOPE.md) for what each comparison measures.
The numbered CSV filenames predate the final table numbering.

## Deliberately excluded

- Original study EEG/gaze recordings and participant-level derivatives.
- Full stimuli code, token-level participant histories, and raw model activations.
- The EEG-teacher fitting/preprocessing pipeline and GPU feature extraction.
- Training datasets, benchmark task text, canonical/generated solutions, and
  hidden execution tests.
- LLM weights, LoRA checkpoints, router checkpoints, and model-loading code.
- End-to-end training, inference, evaluation, scheduling, and deployment runners.
- Experiments and random masks outside the paper's explicitly listed cohorts.
- The manuscript PDF, original schematic illustrations, and workspace Git history.

Program IDs P01–P32 derive from source condition indices, not participant
identities. Region IDs 1–81 enumerate the fixed Figure 4 regions in their existing row order. Benchmark
task IDs preserve pairing across the included conditions but do not distribute
task names or content.

No model performance is claimed from running the supplied unit tests. The
verification/plotting helpers perform inexpensive arithmetic on previously saved
results. The excerpt manifest distinguishes verbatim research functions from
new standalone wrappers and review tooling.
