# Model and data card

## Intended use

A research benchmark for testing whether a pretrained vision encoder adds information to a sparse spatial gene panel. The output is a continuous log marker score in training standard deviations. This project adapts an existing foundation model. It has no diagnostic endpoint and has not been evaluated for clinical decisions.

## Model

| Component | Specification |
|---|---|
| Gene branch | Ridge or linear plus 128 random Fourier features, penalties 0.1, 1, 10 and 100 |
| Image | RGB H&E, 224 × 224 pixels over 47.6 × 47.6 µm |
| Backbone | DINOv2-Small, frozen prefix and trainable query/value adapters in the last four blocks |
| Adapters | Rank 8, scaling factor 2, 49,152 trainable adapter parameters plus a linear head |
| Optimization | Six epochs, batch size 64, AdamW, Huber loss, gradient norm clipped to 1 |
| Learning rates | 0.001 for the head and 0.0002 for adapters, weight decay 0.01 |
| Training seeds | 3481, 7351 and 9811, predictions averaged before fusion |
| Primary fusion | 0.90 × gene score + 0.10 × image score |

No trained predictor is distributed. Fitting requires the source data. The optional baseline uses the UNI representations supplied with CAMEO. The main image experiment starts from the pinned DINOv2-Small weights.

## Access and reuse

| Input | Where to obtain it | What is retained in this repository |
|---|---|---|
| CAMEO-Breast | [Dataset access page](https://huggingface.co/datasets/theislab/CAMEO-Breast) · [Published grouping, Appendix I, Table 3](https://arxiv.org/html/2611.30601v2#A9) | Revision, public slide labels, grouping rules and slide totals for verification |
| README examples | [10x Genomics, FFPE Human Breast with Pre-designed Panel](https://www.10xgenomics.com/datasets/ffpe-human-breast-with-pre-designed-panel-1-standard) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Three 224 × 224 crops of the registered IDC slide and their measured marker totals |
| Gene-order references | [Janesick replicates](https://huggingface.co/datasets/Shaow/humanbreast_xenium_janesick) · [GEO and 10x sources](../morphoniche/cameo/sources.json) | URLs and checksums for the reference files |
| External breast sections | [GSE311609](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE311609) · [Associated study](https://www.nature.com/articles/s41592-026-03089-8) | Accession, selection logic, registration settings and a combined download fingerprint |
| Vision backbone | [DINOv2-Small model card](https://huggingface.co/facebook/dinov2-small) | Revision and weight checksum |

Review the source terms and obtain access directly from the providers before running the full workflow. Keep downloaded content, images, matrices, embeddings, individual predictions, checkpoints, logs and rendered notebooks in private storage. The only benchmark table here summarizes cohorts. Sample labels in code are public dataset identifiers used to group slides or select scan regions.

The original code and notebook code are licensed under the [Apache License 2.0](../LICENSE). Upstream datasets, pretrained weights and third-party software retain their own terms. [CAMEO-Breast](https://huggingface.co/datasets/theislab/CAMEO-Breast) is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Limits

The development set has four patients. The external analysis keeps only sections that passed registration. Shared scans, adjacent cells and repeated masks limit effective sample size. The target depends on the assay, segmentation and transcript capture. There is no evidence here for transfer to other tissues, for unrestricted deployment, or for interpreting seed spread as a calibrated predictive interval. See the [research notes](study.md) for the observed external bias.
