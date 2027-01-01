# Which clipping events can channel signs prevent?

This experiment fixes the signed Q4/K4 products and changes the unsigned partial sums that enter four separate 4-bit converters. Each active layer and KV head receives a single 64-bit sign word. A single stored prefix must work for all queries. The array response is the digitized nominal curve in Fig. 16(a) of Sinangil et al., IEEE JSSC 2021, doi 10.1109/JSSC.2020.3031290. The converter arrangement, full scales, gain choices, and offset range are model assumptions. The results are numerical.

## Design

The comparison protocol is in protocol.md (commit 4ba6fd78). inputs.md and observed.sha256 (4d636b4a) record the changed digest of Gutenberg 1727 before evaluation. The eight new works use a window beginning at token 12,288 after the start line, P = 2,048 and 16 continuation inputs. Local comparisons take positions 0 and 8 across all query heads. For each model, eight separate calibration excerpts determine all settings. The input files give digests for token IDs and cached tensors. A book supplies one paired observation. The models share titles.

Run commands from experiments/polarity in the repository or the directory containing this folder in the supplement. Use a clean directory for any new inference. Earlier masks, transforms and calibration tables under balance, rail, transfer and results are fixed inputs. The parent revision was ccfa9fbbc7dd670146ef2d96230b96ff2a7b00ac.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
bash joint/run.sh audit
```

The offline audit rebuilds the summary, book means, paired effects, perturbations, interventions and Llama historical comparisons. With the two compressed calibration archives in joint/build from the supplement or a fresh model run, run the independent numerical checks too.

```bash
bash joint/run.sh verify
```

For fresh CPU inference use Linux with Python 3.12, g++ with OpenMP, curl, the pinned dependencies and a clean copy. The recorded PyTorch build was 2.8.0+cpu. The scripts fetch checkpoints and plain text from the model hosts and Project Gutenberg, check SHA-256 digests, and regenerate all new experiment records. Live texts can change. If any digest fails, the new file is a different input. Keep the original digests for direct replication. The unmodified parent fetch also obtains two earlier panel files.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash joint/run.sh fetch
bash joint/run.sh model
```

The model command reuses saved states and per-book decoder outputs when present. Remove no data from the reference copy. Use a fresh checkout for a new run. CPU kernels and rounding can vary across platforms. The optional worker.py handles additional decoder books and is unnecessary for the sequential script.

## Results and interpretation

| Model | Active scores | Base clips | Forced at Base | Fixed clips | Base score MSE | Fixed score MSE | Joint − Base KL, nats |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 9,175,040 | 749,172 | 230,931 | 583,819 | 1.1244 | 1.0193 | +0.001047 |
| SmolLM2-135M | 7,372,800 | 849,489 | 277,702 | 693,832 | 0.7070 | 0.5490 | +0.000578 |

The exact classifier allows a different sign word for every score as a relaxation. Each product sign defines one pair of paths. Within each pair, the three plane counts induced by a channel are coupled. Search over feasible splits using the original balance/scripts/envelope.cc and the offset specializations in scripts/build_bounds.py. A forced score clips for every possible word. All active tests check the source support limit of 240 pulses per plane and product sign.

Fixed uses the balance word at the Base converter settings. It reduced clipping and score MSE on each book in both models. Joint chooses between identity, balance and derivative-weighted signs with separate exhaustive calibration. For both primary measures, local output MSE and forward decoder KL, the paired 95% intervals include zero for both models. The random-word bank matches the size of the Joint search. Eight held-out works per model and 128 targets per model limit the generality of the decoder comparisons.

## Reading the files in results/

- q and s identify the two models in the order above. Each prefix labels inputs, masks, grid minima, selected policies, local errors, token-level decoder outcomes, diagnostics, forced counts and the 16 path-offset combinations.
- summary.csv contains means. effects.csv gives arm minus ref, whole-book 95% percentile intervals (50,000 draws), lower-book count, two-sided exact sign-flip p, and omission checks. Probabilities are unadjusted. The two prespecified measures use Joint minus Base.
- limits.csv gives counts for the lower response with negative half-code offset, lower response alone, nominal, upper response alone and upper response with positive half-code offset. The nominal-response offset corners in corners.csv are a stress test. Output MSE at corners need not bound interior values.
- factorial.csv reports two exploratory cross-substitutions of the Joint signs and converter settings. The diagonals are checked against the local records. paired.csv decomposes the Fixed change into newly clipped, resolved, persistent and always-clear scores. Each mass is the mean absolute reference probability on that set of keys per query. The clear set covers only active prefix keys. Both analyses were added after seeing the primary results.
- enumeration.csv checks 6,400 small instances and 6,553,600 assignments after complement symmetry. The independent files check array codes, weighted Gram matrices and attention arithmetic on one selected group per model. The transition records separately use NumPy integer products for every Base and Fixed score. The full verification command searches the stored loss grids and independently reconstructs the weighted words and statistical summaries. It does not rerun inference.
- The Llama files are historical controls. The 96 rows in llama_sample_arm.csv come from micsedlab-afk/shared_prefix_cim at bb476186a93e71c79ccda8bcbd7b20b572fc30a1, results/sram2llm/final_quality_scalar/sample_arm_n8.csv. The twelve reference comparisons use results/quality/llama_causal_nll.csv at the parent revision. historical.csv recomputes contrasts from those samples. No new Llama or PG-19 evaluations are included.

No trained weights, full texts, generated K/V tensors or compiled libraries are distributed in this directory.

## Recurrence across three panels

The descriptive analysis in scripts/three_panels.py was added after the primary test. It checks mask bits, full scales and gains against the earlier tables, reconstructs all means from group and token records and reconciles each book against the archived summaries. It uses both the earlier balance/results files and the new joint/results files. The initial sets have eight different titles per model, with two windows per Qwen title and one per SmolLM2 title. The follow-up and current sets each have eight titles shared across models and one window per title. There are 32 distinct Gutenberg IDs, 24 per model.

| Books with lower values under Fixed | Qwen2.5-0.5B | SmolLM2-135M |
|---|---:|---:|
| Clipping | 24/24 | 24/24 |
| Score MSE | 24/24 | 24/24 |
| Clipped reference probability | 24/24 | 4/24 |
| Local output MSE | 13/24 | 10/24 |
| Forward decoder KL | 17/24 | 9/24 |
| NLL | 11/24 | 14/24 |

See results/panel_books.csv and results/panels.csv. The current panel appears once in these counts. Only the current panel evaluates Joint. Earlier observations informed the current design. No pooled significance test was performed.

## Probability per clipped score

This descriptive analysis uses the same fixed-range intervention and the same book pairs as panels.csv. It examines the complete clipped sets. The removed and added events in paired.csv are different subsets.

For a book with Q query instances, N clipped scores and mean clipped mass M per query, the mean probability of a clipped score is Q M / N. Define x as the Base count divided by the Fixed count and y as the Fixed mean probability per clip divided by the Base mean. Then Fixed mass divided by Base mass is y / x. A decrease in total mass requires y below x. The probabilities come from the common exact rotated reference, including protected keys and the causal suffix in the denominator.

Both models had fewer clips and higher probability per clipped score on every title. The median y was 1.113 in Qwen and 1.415 in SmolLM2. Total mass increased on 0 and 20 titles, respectively. These paired observations describe existing data. The per-score probability is a conditional mean and does not determine the error after the value product or decoder.

The offline audit also regenerates exposure.csv and exposure_summary.csv. A separate decimal-arithmetic calculation checks each record against the original group data in the three sets. Both commands run from experiments/polarity.

```bash
python joint/scripts/exposure.py
python joint/scripts/check_exposure.py
```
