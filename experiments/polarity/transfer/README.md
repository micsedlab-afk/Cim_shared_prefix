# Exact calibration search and decoder transfer for SRAM-CIM attention

The parent project directory is experiments/polarity. Run commands below there on 64-bit Linux. Commit 615aa11 records the cross-book plan and a6e95bc records the development choice. The early abandonment experiment is an additional study. It uses only the original calibration passages.

## Offline audit

Use Python 3.12 and NumPy 2.3.5. The commands require no download of model or text.

```bash
bash transfer/run.sh audit
```

This checks all 9,840 candidate bounds against the exhaustive scores, the pilot cutoffs, winners, intervention assignments, paired comparisons, 1,696 overlapping decoder records, exact Shapley identities and timing summaries. In the companion archive, `bash transfer/run.sh raw` additionally reconstructs the pruning masks from the 41 matrices and repeats 64 random pilot and 64 query order controls.

## Numerical experiment

Use a separate fresh checkout because intermediate tensors and completed trials are cached by name. Follow the Python, torch and g++ setup in the parent README. Use the same CPU build as the parent and install GNU coreutils and curl.

```bash
bash transfer/run.sh fetch
bash transfer/run.sh model
```

The first command verifies the pinned files. The second builds the native kernels and reproduces the model evaluation, calibration benchmark, controls and tables. It reuses the recorded ADC choices and rotations from the parent studies. The prefill implementation is unchanged. The recorded run reused the original calibration caches and all available three-thread development caches. The replay script can generate these caches in a new checkout. Independent windows can be evaluated concurrently. The recorded run used at most four single-thread decoder workers and two three-thread prefill workers. All arms on a passage reuse one cache. Timing involved one CPU thread on a shared host. CPU kernels and rounding can change the stored results across platforms. The audit checks exact agreement of common decoder records with their parent and reports any disagreement.

## Panel and interventions

Calibration uses four windows each from Gutenberg 1342 and 2701. The development panel uses the original odd offsets of 1661 and 1228. The new evaluation takes offsets 12288 and 24576 after the start marker in each of the following works.

| ID | Author | Work |
|---|---|---|
| 84 | Shelley | Frankenstein |
| 98 | Dickens | A Tale of Two Cities |
| 1260 | Brontë | Jane Eyre |
| 345 | Stoker | Dracula |
| 76 | Twain | Adventures of Huckleberry Finn |
| 205 | Thoreau | Walden, and On the Duty of Civil Disobedience |
| 1232 | Machiavelli | The Prince |
| 3207 | Hobbes | Leviathan |

The text and tokenizer digests identify the exact inputs. The manifest stores hashes of the token window and FP16 K and V tensors separately. Each window contains 2048 prefix inputs and 65 subsequent tokens for compatibility with the earlier generator. Only 16 continuation positions and their next-token targets enter this comparison.

Mask m0 uses exhaustive uniform settings throughout. In m1 through m7, bits 0, 1 and 2 enable the projected shortlist in layers 0–7, 8–15 and 16–23 respectively. The development selection m6 retains exhaustive search in layers 0–7. Fixed uses gain 1.06 at all ranges. Endpoint maps the largest code to 15 plus a calibrated integer. Removed sets that integer to zero without changing its coefficient bound. Dense and rdigital are the dense decoder and the rotated Q4/K4 digital reference.

The primary contrast is m7 minus m0 in forward KL from dense. Results are paired by book, with one book as the unit of resampling and sign changes. The secondary local metric compares each attention output to the exact rotated integer computation at dense states. The factorial local scores combine independently measured group losses. Decoder interventions always use full propagation. In bands.csv the rows E, M and L are exact contributions averaged over six orders. Rows labeled only are single-band changes and EM, EL, ML and EML give interaction coefficients.

## Calibration search

The full evaluator and both pruning orders use the same FP32 attention kernel and FP64 nonnegative errors. Grid order sorts full scale first and then gain. The 16 pilot combinations establish a finite upper bound. Each remaining candidate is removed only if its subtotal divided by 112 strictly exceeds that bound. The masked sum is evaluated in the original order with unvisited entries zero. For any choice of query order, nonnegativity ensures that no global minimizer can be discarded under common arithmetic. Padding repeats the first active candidate to a multiple of 16 for execution only. The reported counts include this padding.

The three-way timing rotates the method order for three repetitions per group after warm-up. It includes ADC coding and excludes the upstream teacher pass and unsigned partial construction. The separate comparison against the earlier code uses one rotation across groups. These are CPU calibration measurements. Inference uses exactly the selected 41 ranges and gains. All new runs use the same nominal array transfer and geometry. No new SRAM, timing closure or inference throughput measurement is implied.

## Results and limitations

The ordered test recovered all 41 earlier uniform settings. The matched CPU benchmark fell from 29.09 to 12.45 seconds per 41-group search. It executed 311,776 padded candidate–query rows, versus 1,102,080 for exhaustive enumeration. The earlier projected shortlist shared 25 of the 41 exhaustive settings.

The projected-minus-exhaustive forward KL gap was +0.00951 nats per target on the two development books and −0.00681 on the eight new works. The latter 95% paired book interval was [−0.01125, −0.00346]. The test NLL gap was +0.00300 [−0.01075, +0.01817]. The sign change limits general claims about quality. Keep the finite-grid guarantee and the transfer analysis separate.

The later descriptive checks in squares.csv and influence.csv document two issues. With the late band exhaustive, switching the early setting alone reduced mean test KL by 0.00671. Switching early with the middle band already switched increased it by 0.00137. The mixed contrast I was +0.00808. Every additive approximation on these four measured means incurs at least |I|/4 maximum absolute error because its own alternating sum is zero. Subtracting I times (1,−1,−1,1)/4 attains the bound. The influence check drops equal numbers of the most favorable or unfavorable target differences. This is a deterministic stress test, separate from the paired book analysis.

Reference points include Sinangil et al. (IEEE JSSC, DOI 10.1109/JSSC.2020.3031290), Kim et al. (ACM JETC, DOI 10.1145/3528104), Rakthanmanon et al. (KDD, DOI 10.1145/2339530.2339576), BoA (ICML 2025), IMPQ (arXiv 2509.15455) and selective KV cache protection (arXiv 2607.29076). The early abandonment rule, Shapley decomposition and selective token protection all have prior art.
