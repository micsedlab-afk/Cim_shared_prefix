# Which attention scores must clip under channel sign changes?

This directory accompanies the signed SRAM-CIM attention study. The parent directory is experiments/polarity. The parent numerical study uses the nominal Sinangil response as model input. The sign decomposition, selectable full scales, and application to attention are modeling assumptions. All data here are CPU calculations. The earlier predictive ASAP7 block is in hardware. No new SRAM characterization or GPU timing is implied.

## Replay

From the parent directory in a fresh copy, with Python 3.12 and NumPy 2.3.5, run

    bash balance/run.sh audit

This validates the distributed records without network access, model weights, books or a compiler. It regenerates balance/results/{counts,books,contrasts,sweep}.csv. Use the unmodified CSV files for exact comparisons. The companion archive also includes the two calibration Gram arrays under balance/build. With those files present, run

    bash balance/run.sh raw

This also replays all 32 starting points of each coordinate search one at a time, independently of the batched optimizer. It checks every stored sign, training objective, local optimality and random control. Both audits check overlap with 1,024 token records from transfer/results/test_targets.csv. The offline checks do not regenerate individual model activations or rerun the exact partition solver.

To regenerate the model experiment, start in a separate fresh copy. Use the Python and CPU torch installation in the parent README. Install GNU coreutils, curl and g++ with OpenMP. Model inputs are pinned by revision and byte digests. The download stops on a changed edition. Do not mix intermediate caches across runs. They use the passage name as the file key.

    bash balance/run.sh fetch
    bash balance/run.sh model

A clean run rebuilds two native converter libraries and the clipping solver, creates prefix caches, checks SmolLM2 logits with Transformers, fits both masks and the SmolLM2 240-point grid, and runs all numerical arms. Qwen uses the existing calibrated basis, full scales, and gains shipped under results and rail/results. Precompute thread counts are four for Qwen calibration, three for Qwen test, and one for SmolLM2. Model tests are single-threaded. Independent model and experiment processes ran concurrently in the recorded study. Different hardware, math libraries or thread counts can change quantization ties. Exact overlap checks are deliberate. The main and follow-up protocols are in protocol.md and probe.md. The second test was designed after observing the main panel and before evaluating its eight additional works. Sensitivity, mass attribution and the exact classification are further analyses.

## Model and experiment

Each 64-channel group is a layer and KV head. Qwen2.5-0.5B uses 41 active groups of 48, with seven queries per KV head. SmolLM2-135M uses 77 of 90, with three queries per KV head. The FP16 reserve is one sixth of all prefix rows. Both use a 2048-token dense prefix and 16 teacher-forced continuation inputs. Only the two positions 0 and 8 per query head enter common-state analysis. For Qwen the first panel is the 16-window evaluation documented in transfer/README.md. SmolLM2 uses IDs 74,514,36,1399,11,120,4300,2600 at offset 12288. The follow-up uses the same eight titles for both models, independently tokenized. See probe.md. Calibration is confined to four passages from each of Gutenberg 1342 and 2701. Qwen uses offsets 12 through 15 and 8 through 11 in units of 4096 tokens from the first prose sentences. SmolLM2 uses offsets 3,5,7,9 for both books from the post-marker text. See scripts/model.py and balance/scripts/small.py relative to the parent.

The index q or s denotes the model. The same post-quantization sign word applies to Q and K. The exact integer dot is checked on every trajectory. Orig is identity, balance minimizes the calibration imbalance, stress maximizes it and random uses one deterministic draw. The latter two are local controls only. All four use matched ranges and gains. Short is the prior Qwen projected shortlist and short_bal adds the same balance signs. The gate uses the accepted mask or identity per group. It has no query-time decision. The exact digital arm bypasses analog conversion. It retains downstream fixed-point arithmetic and uses unit reconstruction gain. For SmolLM2 this avoids a nonrepresentable scale-times-gain coefficient in the integer reference. Dense uses neither the hybrid allocation nor converter.

## Numerical interpretation and data dictionary

- design_mask.py computes the two 64-by-64 Gram terms, using only calibration states. A one in a mask flips that coordinate. The stored training risk is per active score. Selecting a local minimum of squared pair imbalance does not minimize the number of clips.
- local.csv files store counts, sums of squared score errors, and means of attention-output squared errors per group and window. The common-state reference uses exact rotated Q4/K4 products, floating-point softmax, and the same cached values, protected rows and causal suffix. The column dense instead compares to dense attention. A clipped score has any unsigned code above 15 before clamping. Exactly 15 is in range.
- exact.csv files partition active scores into never, safe_here (identity safe, another assignment clips), avoidable (identity clips and some assignment is safe) and forced. Every active score lies within the lookup domain. Fixed and induced refer to the transition from identity to balance. Bal_avoidable is the residual above the per-score lower bound. This bound permits different assignments for every dot, which a shared mask generally cannot realize.
- envelope.cc precomputes the largest safe third-plane count for each pair of lower counts. Monotonicity supports an exact branch maximum. For each sign parity the solver first rejects impossible splits using a relaxed test, then checks reachable joint counts by key magnitude. The search budget switches to a three-count subset dynamic program. It never silently classifies a timeout. check_envelope.py compares both paths against full enumeration on 3,072 sparse examples, including all four labels.
- mass.csv records absolute digital reference probability, with suffix and protected keys in the denominator. The normal, free_floor, free_other and free_all columns are attention-output MSE after keeping the top code limit, or removing it for forced scores, all remaining scores, or both. These hypothetical interventions preserve rounding and the fitted reconstruction parameters. Errors need not add.
- sensitivity.csv uses fixed masks and common states. Nominal 0.9 and 1.1 multiply the full scale by those factors. Linear replaces the nominal lookup with the count itself at the original full scale. These are deterministic stress tests of the clipping event only.
- targets.csv and probe_targets.csv store one record per target and condition after full propagation. KL is D(dense || condition), kld uses the rotated digital decoder as reference. NLL uses the true next token. All log quantities use natural units. The clip and coeff columns of diag.csv describe subsequent fixed-point arithmetic, separately from ADC saturation.
- gate.csv contains the fitted decision per group. The raw clips columns are per-window means of counts. The denominator rows is the same for both choices. Mass and mse are means. In probe_local.csv each gated row equals one of two measured local rows. In probe_targets.csv the gated decoder is explicitly recomputed.
- books.csv contains book means, contrasts.csv contains paired differences as arm minus reference, 95 percent paired percentile intervals (50,000 resamples, seed 4103), number of lower books and exact two-sided sign-flip reference over 256 patterns. Clip and mass are fractions. Eight books are the replicate units for each model and panel. No multiplicity adjustment. Interpret exploratory metrics descriptively.
