# MorphoNiche-FM

**Does H&E help predict a missing T-cell marker score in a patient the model has never seen?**

I started with a practical question about sparse spatial panels. If I can measure only 69 genes in a small region of breast tissue, how much more can I learn from the matching histology?

A small image contribution looked useful across four development patients. I kept that contribution fixed when I moved to a second dataset. **Error rose in 11 of 13 external patients**, even though the model got slightly better at ranking regions within a section.

![Adding 10% H&E reduced development MAE by 1.37% and increased external MAE by 5.53%.](docs/transfer.svg)

[Research notes](docs/study.md) · [Reproduce the benchmark](docs/reproduce.md) · [Model and data card](docs/model-card.md) · [Calibration notebook](notebooks/calibration.ipynb)

## The result I would look at first

The primary comparison assigns 90% of the prediction to genes and 10% to a fine-tuned DINOv2-Small ensemble. I chose the comparison before scoring the external expression data. Lower mean absolute error (MAE) is better. Each patient has equal weight.

| Predictor | CAMEO MAE | External MAE | External Spearman ρ |
|---|---:|---:|---:|
| Genes | 0.41723 | **0.43079** | 0.6045 |
| Genes + 10% H&E | **0.41151** | 0.45460 | **0.6148** |
| Genes + 5% H&E | 0.41341 | 0.44170 | 0.6114 |
| Genes + uncertainty-weighted H&E | 0.41437 | 0.44036 | 0.6111 |
| H&E alone | 0.66629 | 0.85617 | 0.2943 |

MAE uses the training target standard deviation. External MAE increased by **0.02381** with the 10% blend (95% paired patient bootstrap interval 0.00939 to 0.03715). The [aggregate table](morphoniche/benchmark.csv) uses the protocol's gain convention, so an increase in error appears there with a negative sign.

The most informative control was to shuffle images within each section. Correct pairing helped the blend in all 13 external patients. The image model also overestimated the marker score in every patient. A useful local signal can still pull the prediction too high.

## Try it without tissue data

From a checkout with Python 3.11 or 3.12 in a fresh environment, run

```bash
python -m pip install .
python -m morphoniche verify
python -m morphoniche demo
```

`verify` checks the saved cohort averages and recomputes the two percentages above. `demo` uses synthetic scores to show how a shared offset changes MAE even when ranking stays fixed. Neither command trains a model. The [notebook](notebooks/calibration.ipynb) lets you vary the offset.

## What the experiment involved

- **Verify the inputs.** Recover 280 gene positions against source matrices. Check H&E orientation against cell centroids on seven slides. Keep sections from one patient together.
- **Withhold three genes.** Predict log-transformed CD3E, CD3G and TRAC counts per cell in a 47.6 µm square. Draw three masks of 69 other genes. Compare Ridge models with an image encoder adapted by low-rank updates.
- **Test repeatability.** Compare fresh training processes using losses, adapter tensors and predictions. Fit three rank-8 models per training split only after the repeat check passes.
- **Test transfer.** Train on 3,584 CAMEO niches. Apply the [fixed evaluation protocol](morphoniche/protocol.txt) to 6,601 matched niches from GSE311609. Six of 19 candidate sections failed registration checks.

Four development patients leave a lot of room for one patient to drive a result. The external sections also share six scans. I would treat these estimates as a benchmark for this particular transfer, with the failed transfer as the main finding.

## Repository guide

| Location | What to inspect |
|---|---|
| [cameo](morphoniche/cameo) | Gene order, sampling, image pairing and orientation |
| [ridge.py](morphoniche/ridge.py) · [gates.py](morphoniche/gates.py) | Patient splits, nested model selection and learned gates |
| [vision](morphoniche/vision) | DINOv2, LoRA, independent repeats and checkpoint replay |
| [ensemble.py](morphoniche/ensemble.py) · [blend.py](morphoniche/blend.py) | Seed spread, fusion policies and controls |
| [external](morphoniche/external) | Provenance, registration, polygon matching and scoring |
| [tests](tests) | Synthetic checks for leakage, registration, fusion and reporting |

The repository contains source code, public reference identifiers and cohort-level results. Obtain the original data and pretrained backbone separately under their respective access terms. [Access and reuse notes](docs/model-card.md#access-and-reuse)
