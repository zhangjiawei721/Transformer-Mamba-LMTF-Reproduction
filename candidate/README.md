# Reproducing the ETTh1 experiments

This resource accompanies *Transformer and Mamba Models for Long-Term Multivariate Time-Series Forecasting: A Review*. Start with the smallest download that answers your question. The five resource archives are organized for the v1.0 release. Version 1.0, release tag v1.0. Repository: https://github.com/zhangjiawei721/Transformer-Mamba-LMTF-Reproduction. Maintainer: Jiawei Zhang.

| Question | Archives to extract together | External inputs |
|---|---|---|
| Can I reproduce the reported statistics? | 01-reader.zip and 04-science.zip | Python 3.10 or later for the standard-library check |
| Can I reproduce the errors from individual forecasts? | Add 03-predictions.zip | ETTh1.csv, NumPy, pandas and scikit-learn |
| Can I run an original model? | 01-reader.zip, 04-science.zip and 02-weights.zip | Fixed model sources, Linux GPU environment and, for scoring, ETTh1.csv |
| Can I train independently? | 01-reader.zip and 04-science.zip | Fixed model sources, data and Linux GPU environment |
| Which files belong to which endpoint? | 05-resource-guide.zip | Contains the 36-row file map and member hashes for archives 01–04 |

Place the archives in a new directory. Verify their bytes against the separately supplied SHA-256 receipts. Extract each selected archive once into the same empty workspace. For example, after verifying the guide archive itself:

```bash
unzip -n 05-resource-guide.zip
sha256sum -c --ignore-missing ARCHIVES_01_TO_04.sha256
unzip -n 01-reader.zip
unzip -n 04-science.zip
cd candidate
python -B record_stats.py
```

The compact check uses the reported endpoints, validation histories, CUDA Event samples and sanitized operator records. It checks 12 three-seed groups, 309 training epochs, 12 budget selections, 48 timing groups and all eight diagnostic conditions. Use the sample SD across training seeds. The three timing groups within a condition are technical repeats.

## Recalculate forecast errors on CPU

Extract 03-predictions.zip beside the other archives. The 32 float32 NPYs contain standardized predictions in original window, horizon and variable order. Get the unmodified data from the commit-pinned ETDataset source in `data_identity.json`. Retain its attribution and cite Zhou et al., *Informer* (AAAI 2021). Run the following in `candidate/`:

```bash
mkdir -p ../data
curl --fail --location "$(python -c "import json;print(json.load(open('data_identity.json'))['url'])")" -o ../data/ETTh1.csv
echo 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066  ../data/ETTh1.csv' | sha256sum -c -
python -B offline.py --data ../data/ETTh1.csv --predictions ../pred --report ../forecast-verification.json
```

The verifier fits the scaler on the first 8,640 training rows, reconstructs targets for H96 and H336, verifies their payload hashes and checks all 36 logical endpoints. Use a new report filename. The source CSV and true arrays are obtained or reconstructed locally.

## Prepare a GPU environment and obtain the model sources

The GPU runtime requires Linux x86-64, CPython 3.10.21, PyTorch 2.0.1+cu118, CUDA build 11.8, cuDNN 8700, driver 580.76.05 and Triton 2.0.0. The runtime checks the pinned dependencies, three implementation/extension fingerprints, a dedicated visible GPU, FP32, disabled TF32 and the absence of causal-conv1d. See `reader-requirements.txt`, `extension_hashes.json` and the observed package inventory. In a separate reader environment the proposed installation sequence is:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu118 'torch==2.0.1+cu118'
python -m pip install -r reader-requirements.txt
wheel=mamba_ssm-1.2.0+cu118torch2.0cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
curl --fail --location "$(python -c "import json;print(json.load(open('wheel_identity.json'))['url'])")" -o "$wheel"
echo "7fc91b3a47cffe316cb5c09ee651783a67109af00a0ce138d30535e7a12121d5  $wheel" | sha256sum -c -
python -m pip install --no-deps "./$wheel"
python -m pip check
```

Follow `MANUAL_SOURCES.md` for all 17 pinned source destinations, URLs, raw and expected SHA-256 values. It includes the single local import adaptation. The S-D-Mamba model, Mamba_EncDec and Embed are obtained from upstream at e7e8bf04066135afa43d85b0a87afa97cda16e3f. Check applicable rights before obtaining, adapting or redistributing those files. Retain the notices for shared components, including RevIN and the mixed-origin attention file. In `candidate/` run `python -B verify_sources.py` after placing the files. The command stops on a mismatch.

## Replay original checkpoints

Extract 02-weights.zip in the workspace. Each original checkpoint digest identifies one directory containing `tensors.safetensors` and `metadata.json`. The reader verifies the accepted public index, both file hashes, the tensor descriptors and version tree. Share the same files when endpoints reference the same weight. Each invocation below uses a new output directory:

```bash
python -B run.py score-history --converted ../weights --data ../data/ETTh1.csv --out ../work/history-replay
python -B run.py score-c02 --converted ../weights --data ../data/ETTh1.csv --out ../work/budget-replay
python -B run.py benchmark --converted ../weights --out ../work/timing
python -B run.py diagnose --converted ../weights --benchmark ../work/timing --out ../work/diagnostic
```

The benchmark runs eight sequential processes, each at B1 then B32, with 50 warmups and three groups of 200 CUDA Event samples per condition. Diagnosis uses a separate instrumented forward for each of eight conditions and binds to the benchmark session. The measurements describe implementations under the recorded conditions. New traces can contain device identifiers and local paths.

## Train from scratch

```bash
python -B run.py train-history --data ../data/ETTh1.csv --out ../work/history-training
python -B run.py score-history --trained ../work/history-training --data ../data/ETTh1.csv --out ../work/history-new-scores
python -B run.py train-c02 --data ../data/ETTh1.csv --out ../work/budget-training
python -B run.py score-c02 --trained ../work/budget-training --data ../data/ETTh1.csv --out ../work/budget-new-scores
```

Full training dispatches 24 historical configurations or six budget trajectories. To select a single training or scoring run, append `--run-id` and the exact ID from `science/endpoints.tsv` (e.g. `C02A_PatchTST_H336_s2023` for the budget study). New checkpoints carry their own embedded state layout. Validation choices and weight identities determine reuse on each new trajectory. Original timing and diagnostic replay use the eight original seed-2023 checkpoints.

## Scope, attribution and citation

The 32 conversions and strict CPU model loads were checked against the original serialized tensor storage and module metadata. Same-server reader validation replayed eight historical endpoints and four budget endpoints in 11 actual scoring passes. All 12 prediction payloads matched the originals byte for byte. The benchmark and diagnostic entries completed 16 and eight conditions respectively. Separate reader validation receipts are in the guide under `reader_functional_validation/`. Official scientific records remain under `candidate/science/`.

A clean installation on a different computer and from-scratch training via this reader have yet to be tested. The two historical training batches lack complete contemporaneous environment locks. The original wheel build log and exact build commit remain unavailable. Hardware, kernel selection and timing can differ across installations.

The dispatcher requires one GPU reported by nvidia-smi, matching visible CUDA device identity and no competing compute process. The driver and dependency versions above are exact gate values. The dispatcher sets PYTHONHASHSEED and CUBLAS_WORKSPACE_CONFIG=:4096:8. Autocast must be off. Benchmark telemetry requires an idle device before launch, temperature below 85 °C, at least 2048 MiB free and no reported active thermal slowdown. Compact statistics run independently on CPU.

Cite Jiawei Zhang, ETTh1 Reproduction Resources for Transformer and Mamba Models for Long-Term Multivariate Time-Series Forecasting: A Review, version 1.0. See CITATION.cff. MIT applies to study-authored experimental code only to the extent the author has authority to license it. CC BY 4.0 applies to scientific records, standardized forecasts and all 32 converted model weights with their layout metadata. Credit Jiawei Zhang, identify version 1.0, link the license and indicate changes. Third-party material and inherited portions retain their applicable notices. See LICENSE_SCOPE.tsv at the repository root or in 05-resource-guide.zip for individual archive paths. Administrative documentation and packaging files carry no additional blanket license.
