# Signed conversion and value accumulation in shared-prefix SRAM-CIM

The model study holds the exact signed Q4/K4 dot product fixed under a simultaneous channel sign change. The circuit study tests signed and offset-binary value paths on the same integer traces. The SRAMs and the nominal pulse response are literature inputs. OpenROAD operates on predictive ASAP7 standard-cell blocks. All area extrapolations are conditional. See the accompanying tables for endpoints and evidence limits.

## Layout

- protocol.md records the primary comparison. The first-step diagnostic in scripts/mechanism.py is an exploratory follow-up. Token identities are represented by window hashes. No text, model weights, training caches, foundry data or precompiled tools are redistributed.
- scripts/fit.py searches channel sign patterns and modeled ADC full scales using eight earlier passages. scripts/score.py runs dense, digital and nominal conversion paths. All models use identical H7 assignment on the hybrid paths. scripts/proof.py checks the derivation against finite examples. See THEORY.md for the argument.
- hardware/rtl includes the signed control, a different register cut, offset-binary arithmetic with explicit correction, the 64-channel sign encoder and test harnesses. The raw offsetdot output is an internal quantity. It requires the denominator correction to represent the signed result.
- previous/ contains the earlier selected single-queue RTL, control timing summaries, H7/H8 comparisons and historical checks. Its 128-channel synthetic configuration differs from the 64-channel numerical study. The files under previous/fusion/select override the same filenames under previous/fusion/rtl. Use previous/fusion/late/maxrow.sv instead of rtl/maxrow.sv. The complete earlier physical archive retains the large synthetic test inputs.
- The frozen tables are inputs to this experiment. The prior ADC range search and the earlier H7 assignment are held fixed. No weights or past firmware are needed for the offline audit.

## Running on 64-bit Linux

Run in this directory, in a fresh checkout. Build caches are keyed by passage. Use a new directory when changing the model or settings. The recorded experiments used Python 3.12. All numerical comparisons run on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5
bash run.sh audit
```

For a complete numerical rerun, install g++ with OpenMP, curl and GNU coreutils. Start from the environment above. Project Gutenberg can change editions. The text files must match the pinned byte digests. The original run reused eight prefill caches from the earlier work and generated the test caches afresh. Different thread counts and BLAS versions can change ties in quantization. Compare passage-level records.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
bash run.sh fetch
bash run.sh model
```

For the hardware work, install GNU make and Perl. Install the pinned OpenROAD build or set OPENROAD to its executable. The platform fetcher verifies all 24 platform files. The flow uses TT, SS and FF Liberty and one extracted RC network per layout. The sign encoder uses a separate hold repair budget for the short XOR paths. To rerun the model trace test, first complete the model command. The random tests and physical designs can run independently.

```bash
python -m pip install verilator==5.54.0 yowasp-yosys==0.72.0.0.post1310
export PATH="$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')/verilator/bin:$PATH"
mkdir -p engine
curl -fL https://github.com/The-OpenROAD-Project/OpenROAD/releases/download/26Q4-5157-gb9ea992711/openroad-26Q4-5157-gb9ea992711-linux-x86_64.tar.gz -o engine/openroad.tar.gz
echo 'bf53a8cfaa36f407a0121297b350be7b331ccd3063eb0dbc6ed93b6f8395a01d  engine/openroad.tar.gz' | sha256sum -c -
tar -xzf engine/openroad.tar.gz -C engine
export OPENROAD="$PWD/engine/usr/bin/openroad"
bash run.sh hardware
bash run.sh trace
```

The offline audit checks numerical tables, identities, archived simulation receipts and physical summaries. It does not rerun synthesis or inference. The companion archive also includes routed design exchange files, post-route netlists, parasitics and per-corner timing reports. With that archive, run `cd hardware && python scripts/collect.py` to rebuild the physical tables.

## Provenance

The Qwen2.5-0.5B base checkpoint and four source books are pinned in scripts/fetch.sh, inputs.sha256 and books.sha256. The converter uses a digitization of the nominal curve from [Sinangil et al., JSSC](https://doi.org/10.1109/JSSC.2020.3031290), Fig. 16(a). Both the sign decomposition and calibrated converter ranges are project models. The density inputs in previous/results/area.csv refer to the [VLSI Circuits 2020 HD macro](https://doi.org/10.1109/VLSICircuits18222.2020.9162985) and [Yokoyama et al., JSSC, Table II](https://doi.org/10.1109/JSSC.2022.3229828). The digital study uses ASAP7 RVT through the pinned ORFS snapshot. The isolated test blocks and projected layer are separate evidence. No iso-area GPU or measured chip advantage is inferred.

Use the TT synthesis and SS-driven layout controls in hardware/results/physical.csv. Each layout uses one extracted RC network with TT, SS and FF cell timing. The slow flow also changes the design clock and hold target. Cells with and without taps are reported separately. Both signed versions use the same floorplan and constraints in each flow. Numerical logit and coefficient overflow counts are distinct from saturation inside the ADC.
