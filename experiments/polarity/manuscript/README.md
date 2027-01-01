# Clipping Limits and Channel Polarity in Four-Path SRAM Compute-in-Memory Attention

[Read the manuscript (PDF)](paper.pdf) · [LaTeX source](paper.tex) · [Experiment records and protocol](../joint/README.md)

Author manuscript prepared for IEEE Transactions on Circuits and Systems for Artificial Intelligence, January 2027.

The study tests when a sign assignment can prevent saturation in four separately digitized unsigned partials. It uses a published SRAM response curve and a numerical model of conversion and decoding. The 16,547,840 scores in the eight-book experiment form part of the 58,818,560 scores across the three book sets. The three-set comparison is descriptive.

## Build the paper

The three vector figures, results table and IEEEtran class are provided. From the repository root, use pdfLaTeX with the standard packages amsmath, amssymb, graphicx, booktabs, cite and url.

```bash
cd experiments/polarity/manuscript
for pass in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error paper.tex || exit 1
done
```

To regenerate the table and plots first, run `python tables.py` and `python figures.py` from this folder with NumPy, Matplotlib and the Liberation Serif font available. PDF metadata can change between builds.

## Verify the published results offline

Run the following from the repository root in a fresh checkout. The recorded analysis used Python 3.12 and NumPy 2.3.5. The checks use the saved results and calibration arrays. The [experiment instructions](../joint/README.md) describe fresh inference separately.

```bash
cd experiments/polarity
sha256sum --quiet -c manuscript/SHA256SUMS
python check_paper.py
python check_release.py
mkdir -p joint/build
cp -n manuscript/calibration/?_cal.npz joint/build/
bash joint/run.sh verify
python check_paper.py
```

The two calibration archives contain numeric matrices and loss grids for Qwen2.5-0.5B and SmolLM2-135M. These support the independent checks of sign selection and 141,600 stored losses. They contain no weights or raw texts. The original 362 research files are pinned in [GIT_FILES.json](../GIT_FILES.json) at [fec171b0](https://github.com/micsedlab-afk/Cim_shared_prefix/commit/fec171b0d86eabd4211e1d575de2181c5cae59d4). The checksum list covers the additional manuscript and verification files.
