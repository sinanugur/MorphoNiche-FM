# MorphoNiche-FM

**Does H&E help predict a missing T-cell marker score in a patient the model has never seen?**

I adapted DINOv2-Small with LoRA to test whether a matching hematoxylin and eosin (H&E) image adds predictive value to a panel of 69 genes in breast tissue. I held out entire patients so that sections from the same person always stayed together.

<p align="center">
  <img src="docs/he-low.jpg" width="32%" alt="Low magnification H&amp;E showing pink tissue, clusters of purple nuclei and fat cells">
  <img src="docs/he-intermediate.jpg" width="32%" alt="Intermediate magnification H&amp;E showing clusters of cells among pink collagen bundles">
  <img src="docs/he-high.jpg" width="32%" alt="High magnification H&amp;E showing individual dark purple nuclei and surrounding tissue">
</p>

*Breast lobular carcinoma at [low](https://commons.wikimedia.org/wiki/File:Lobular_carcinoma_-_low_mag.jpg), [intermediate](https://commons.wikimedia.org/wiki/File:Lobular_carcinoma_-_intermed_mag.jpg) and [high](https://commons.wikimedia.org/wiki/File:Lobular_carcinoma_-_high_mag.jpg) magnification. These illustrative H&E images by Nephron ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)) were not used for training or evaluation.*

Giving the image 10% of the prediction reduced mean absolute error (MAE) by **1.37%** across four CAMEO patients. I kept that weight fixed for GSE311609. **MAE rose by 5.53%**, with higher error in 11 of 13 external patients. The blend still ranked regions slightly better within sections on average.

![Adding 10% H&E reduced development MAE by 1.37% and increased external MAE by 5.53%.](docs/transfer.svg)

[Research notes](docs/study.md) · [Reproduce the benchmark](docs/reproduce.md) · [Model and data card](docs/model-card.md) · [Calibration notebook](notebooks/calibration.ipynb)

## The result I would look at first

The primary comparison assigns 90% of the prediction to genes and 10% to a fine-tuned DINOv2-Small ensemble. I chose the comparison before scoring the external expression data. Lower MAE is better. I calculated Spearman’s ρ within each patient to measure how well the predictions ranked tissue regions. Each patient has equal weight.

| Predictor | CAMEO MAE | External MAE | External Spearman ρ |
|---|---:|---:|---:|
| Genes | 0.41723 | **0.43079** | 0.6045 |
| Genes + 10% H&E | **0.41151** | 0.45460 | **0.6148** |
| Genes + 5% H&E | 0.41341 | 0.44170 | 0.6114 |
| Genes + uncertainty-weighted H&E | 0.41437 | 0.44036 | 0.6111 |
| H&E alone | 0.66629 | 0.85617 | 0.2943 |

MAE uses the training target standard deviation. External MAE increased by **0.02381** with the 10% blend (95% paired patient bootstrap interval 0.00939 to 0.03715). The [aggregate table](morphoniche/benchmark.csv) uses the protocol's gain convention, so an increase in error appears there with a negative sign.

I shuffled image scores within each section 32 times. For every external patient, the correctly paired blend had lower MAE than the average shuffled blend. Yet genes alone still beat the correctly paired blend in 11 patients. The image model overestimated each patient’s mean marker score, so even a useful local signal could pull the estimate too high.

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
- **Withhold three genes.** For each 47.6 µm square, sum CD3E, CD3G and TRAC transcripts, divide by the number of valid cells, then apply `log1p`. Predict this one score using three separate panels of 69 other genes.
- **Test repeatability.** Compare fresh training processes using losses, adapter tensors and predictions. Repeat five fits in a fresh process before completing the three-seed rank-8 ensemble for each training split.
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

## Data and credit

I used [CAMEO-Breast](https://huggingface.co/datasets/theislab/CAMEO-Breast) from [Kuijs et al.](https://arxiv.org/abs/2611.30601), based on the breast tissue study by [Janesick et al.](https://www.nature.com/articles/s41467-023-43458-x). The dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The external benchmark uses the breast sections of [GSE311609](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609). The image encoder starts from [DINOv2-Small](https://huggingface.co/facebook/dinov2-small).

The repository contains source code, public reference identifiers and cohort-level results. Obtain the original data and pretrained backbone separately under their respective access terms. [Access and reuse notes](docs/model-card.md#access-and-reuse)

## License

The original code, including the notebook code, is licensed under the [Apache License 2.0](LICENSE). Datasets, pretrained weights and third-party software retain their own terms.
