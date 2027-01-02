# ADC Clipping Limits in Four-Path SRAM Compute-in-Memory Attention

[Manuscript](paper.pdf) · [Scope and divergence from the shared-prefix study](../SCOPE.md) · [Protocol](../joint/protocol.md) · [RTL replay](verification/replay.csv)

The article evaluates a sign mask for a resident key representation. The experiment uses one prefix length and a numerical model derived from the published nominal SRAM curve. Separate digital blocks have routed ASAP7 results. The [scope note](../SCOPE.md) records the change in research objective.

## Article and records

| Article | Source |
|---|---|
| Table I and Table X | Methods and numerical results as cited. The final two rows of Table X use the matched Identity comparison. |
| Fig. 1, Tables II and III | [Datapath](datapath.py), [calibration](../joint/scripts/fit_joint.py), [receiver](../rail/scripts/guarded.py) |
| Figs. 2–4 and Tables IV–VII | [Numerical records](../joint/results) and [analysis](../joint/scripts) |
| Table VIII | [Encoder and accumulators](../hardware/results/physical.csv), [score unit](../rail/hw/results/physical.csv) |
| Table IX | [Verilator replay](verification/replay.csv), [wrapper](verification/boundary.sv), [C++ model](verification/boundary.cpp), [reference](verification/capture.py) |

The paper uses Identity, Balanced and Refit for the recorded identifiers base, fixed and retuned. Pair, Joint and Random use their lowercase identifiers. Digital hybrid maps to rdigital. Dense maps to dense. The 16,547,840 unique scores in the eight-book study are included in the 58,818,560 across all three sets. Replaying a second mask doubles the number of score-unit outputs. It leaves the number of unique input pairs unchanged.

## Build the paper

From this directory use pdfLaTeX with the supplied IEEEtran class and the standard amsmath, amssymb, graphicx, booktabs, cite and url packages. The four vector figures and generated table are supplied.

~~~bash
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error paper.tex || exit 1
done
~~~

For regeneration run the following first with NumPy, Matplotlib and Liberation Serif installed.

~~~bash
python tables.py
python figures.py
python datapath.py
~~~

## Verify the archived results offline

Run the remaining commands from experiments/polarity in a clean checkout. The archive uses this directory as its root. The recorded analysis used Python 3.12 and NumPy 2.3.5. The checks read the saved losses, matrices and hardware records. The last analysis command regenerates derived CSVs in place.

~~~bash
sha256sum --quiet -c manuscript/SHA256SUMS
python check_paper.py
python check_release.py
python manuscript/verification/verify.py
mkdir -p joint/build
cp -n manuscript/calibration/?_cal.npz joint/build/
bash joint/run.sh verify
python check_paper.py
~~~

The two calibration archives contain numeric matrices and loss grids for the two models. The checks cover 141,600 stored losses. The original 362 research files are pinned in [GIT_FILES.json](../GIT_FILES.json) at [fec171b0](https://github.com/micsedlab-afk/Cim_shared_prefix/commit/fec171b0d86eabd4211e1d575de2181c5cae59d4). The checksum list covers the additional manuscript, scope and verification files.

## Recreate the RTL replay

Use Linux with a little-endian CPU, Python 3.12, GCC with OpenMP, make, curl, Verilator (tested with 5.054) and the [pinned packages](../requirements.txt). Install the CPU build of PyTorch 2.8.0. Use a fresh checkout for this run. The first step downloads the two checkpoints and text inputs. The helper restores known changes in four Gutenberg headers and footers and requires every final input to match its recorded SHA-256. With verified model directories supplied through DATA and SMALL, pass --books-only to the helper.

~~~bash
python manuscript/verification/prepare_verified_inputs.py
bash manuscript/verification/prefill.sh
bash manuscript/verification/run.sh q s
(cd hardware && bash scripts/check.sh)
python manuscript/verification/verify.py
~~~

The prefill step checks all token, key and value digests. The replay compares RTL with an integer reference for both masks and checks its per-model summary against the archived CSV. Model weights, texts, caches and binary stimuli remain local. The C++ model between the encoder and score unit implements the four-path conversion. The accumulator test uses separate generated inputs. The post-route area and timing records are from the existing ASAP7 layouts. The hardware table uses independent minimum slacks over TT, SS and FF and functional area excluding taps. See the [experiment instructions](../joint/README.md) for the full calibration and decoder procedure.
