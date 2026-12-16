# E09 training-budget protocol

## Question

Does more optimization improve held-out bracket prediction on the frozen E02 relative-layout task? A fixed-capacity run can distinguish training fit from transfer. Separating capacity from architecture will require another experiment.

## Fixed controls

- Train on the unchanged seed-29 E02 relative-layout training split using the same scalar one-block model, width 8, two heads, 16 positions, vocabulary and Adam updates (learning rate 0.01).
- Use seeds 1, 2 and 3, all three position modes, and both fixed and random-shift training. Keep E02's separate example RNG (seed + 1) and shift RNG (seed + 100, uniform 0–2), drawing one example per optimizer update with replacement.
- Measure nested checkpoints at 400, 1,600 and 6,400 updates on each uninterrupted trajectory. Use a separate 40-update seed-1 fixed-absolute timing pilot to check execution cost before starting the full matrix. The pilot contributes no quality measurements.
- Consider 25,600 only if at least one configuration's three-seed pooled offset-0 calibration mean improves from 1,600 to 6,400 by at least 0.02 nats or 2 percentage points in both-correct pair accuracy, and the measured aggregate throughput projects at most 30 additional wall minutes for the entire matrix on the same worker allocation. Evaluate the gate using training throughput and calibration only. Recommend the smallest checkpoint within 2 percentage points of the best pooled calibration pair accuracy and 0.02 nats of its NLL, pooled equally across the six configurations. If no checkpoint meets both, prefer highest pair accuracy, then lowest NLL, then fewer updates. Checkpoint selection and the optional extension do not use test scores.

## Measurements

- Record update count, cumulative scored targets and distinct sampled examples. Report online all-target pre-update NLL by checkpoint interval and fixed-checkpoint train next-closer accuracy, NLL and both-correct pair accuracy at offset 0, separately from calibration and test scores. Score next closers with the full model vocabulary. Report per-seed counts and NLL.
- Primary diagnostics are the unchanged E02 relative-layout cells and contrasts at offsets 0 and +2, broken down by layout and target distance. Calibration uses the frozen seen-layout cells at offset 0. Reuse the earlier E02 full-completion (exact and answer/EOS NLL) and matched-length next-closer probes on the same trained weights as secondary diagnostics. These are cross-corpus inputs with different prompt length/body and completion requirements, so they do not isolate structural depth and cannot be compared directly to the originally trained E02 models.
- Reserve the complete triple enumeration of the previously unused fully nested three-pair tail `((()))` for one fresh check at the calibration-selected budget. Use the unchanged E02 contrast renderer, offsets 0 and +2, and no new training examples. Verify disjoint prompts and match this layout to distance-7 historical cells. Score the existing capped and uncapped adjacent-pair heuristics alongside an oracle that picks the second adjacent unmatched opener in this grammar. The latter can succeed without parsing and limits any structural claim. The fresh layout is chosen a priori and will not drive budget selection.
- Report parameter count, exact binary64 weight payload and binary64 Adam-moment payload separately. No portable checkpoint format is available in the frozen reference. Evaluation checkpoints are in-memory states, with neither a weight file nor optimizer/RNG checkpoint overhead to report.
- Record wall and process CPU training/evaluation time per model, throughput, data build time, host CPU, Python version, worker count and total elapsed time. Exclude evaluation from training throughput. Record parallel aggregate elapsed time separately.

No existing dataset, optimizer, model or held-out test split is changed. Any scope reduction after the pilot will be recorded with its cost rationale.
