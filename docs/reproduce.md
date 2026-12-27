# Reproduction guide

There are three distinct checks. The small example runs locally with NumPy. A complete reproduction requires source access and a CUDA GPU. The final comparison checks private output tables against the distributed cohort averages.

## 1. Review without data access

Use Python 3.11 or 3.12. Run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m morphoniche verify
python -m morphoniche demo
python -m unittest discover -s tests -p test_release.py
python tools/draw.py
```

Expected changes in MAE are −1.37% for CAMEO and +5.53% for GSE311609. The chart is drawn from ten rows of [published aggregates](../morphoniche/benchmark.csv). These rows cannot independently reconstruct a bootstrap or a model fit.

Use the installed environment as the kernel for [the calibration notebook](../notebooks/calibration.ipynb) if you have Jupyter. The script and notebook do not require Jupyter for the tests.

## 2. Prepare a full rerun

I used Linux and separate Python environments for analysis and GPU work. The two extras pin different versions of NumPy and PyArrow. Install them separately. These are direct dependency pins, not complete system images. The reference GPU builds used PyTorch 2.11.0 with CUDA 13.0. An H200 NVL was used for the repeatability experiment and an L40S for external transfer. Results can vary across hardware and software builds.

```bash
python3.11 -m venv .analysis
python3.12 -m venv .vision
.analysis/bin/python -m pip install '.[research]'
.vision/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.vision/bin/python -m pip install '.[vision]'
export MORPHONICHE_WORK="$PWD/.work"
umask 077
```

Choose an empty private work directory and keep the same value of `MORPHONICHE_WORK` across sessions. The default is `.work` relative to the current directory. The code creates `data`, `models` and `results` there. The historical phase numbers in intermediate filenames preserve the original protocol and checksums. Keep assertions enabled.

Obtain [CAMEO-Breast access](model-card.md#access-and-reuse) and use an authenticated Hugging Face CLI in a separate tools environment. Install `curl` for GEO downloads. Retain the local download metadata alongside all 82 Arrow shards. Allow space for the complete CAMEO snapshot, references, 10.68 GiB of compressed external files, unpacked scans, caches and checkpoints.

```bash
hf download theislab/CAMEO-Breast --repo-type dataset \
  --revision 72673793952c4fceceb287aaecaa38ae99611c09 \
  --local-dir "$MORPHONICHE_WORK/data/CAMEO-Breast"
```

The source audit checks the shard list and recorded revision. It does not hash every Arrow shard. The reference downloads check SHA-256 and require byte-range support for archives. The weights stage checks the backbone checksum. GEO provenance checks a combined fingerprint over the 84 file hashes.

## 3. Run in order

Each command starts its component modules in fresh processes. Only `prepare`, `weights` and `geo` download inputs. The vision environment only needs a GPU for `train`, `transfer` and the optional `sweep`.

```bash
.analysis/bin/python -m morphoniche run prepare
.analysis/bin/python -m morphoniche run weights
.vision/bin/python -m morphoniche run smoke
.vision/bin/python -m morphoniche run train
.analysis/bin/python -m morphoniche run development
.analysis/bin/python -m morphoniche run geo
.analysis/bin/python -m morphoniche run register
.analysis/bin/python -m morphoniche run niches
.vision/bin/python -m morphoniche run transfer
.analysis/bin/python -m morphoniche run score
.analysis/bin/python -m morphoniche compare
```

| Stage | Check before interpreting results |
|---|---|
| prepare | All 280 columns verified across seven slides, 3,584 rows, inspect the orientation report in `results/registration.json` |
| weights and smoke | Pinned DINOv2-Small weights, frozen-prefix equivalence, zero-initialized adapter parity and gradients |
| train | Probe attention, run five baseline fits, repeat in reverse order, then complete 30 distinct split and seed combinations |
| development | Refit gene candidates with inner patient selection, verify image prediction hashes and write `phase5_summary.csv` |
| geo | Rebuild section mapping from GEO, verify file identities, panels, cell IDs and spatial overlap |
| register | Check all 19 sections using morphology only. Inspect `phase6_registration.csv` for 13 passing sections before proceeding |
| niches | Plan fields, extract registered patches and independently verify counts and pairing. Expect 6,601 fields |
| transfer | Fit three source-only adapters, predict held-out fields and reload checkpoints on CPU for a sample from each section |
| score | Refit Ridge on source data, run controls and bootstrap, then independently reconstruct scores with a direct solve |
| compare | Check all ten method summaries against the published values at absolute tolerance 0.000001 |

If an upstream input, registration decision or model fingerprint changes, investigate before comparing scores. Training directories reject accidental overwrites. Start an independent reproduction under a new work directory. A changed GPU prediction can affect the reported MAE even if the within-device repeat check passes.

### Exploratory branches

After `prepare` and `weights`, the following pair runs the UNI baseline and the earlier frozen versus rank 4, 8 and 16 sweep with learned gates. The sweep uses the original attention defaults and is exploratory. Its predictions do not feed the primary result.

```bash
.analysis/bin/python -m morphoniche run baseline
.vision/bin/python -m morphoniche run sweep
```

### Tests and release hygiene

```bash
.analysis/bin/python -m unittest discover -s tests -p test_panels.py
.analysis/bin/python -m unittest discover -s tests -p test_ensemble.py
.analysis/bin/python -m unittest discover -s tests -p test_transfer.py
.vision/bin/python -m unittest discover -s tests -p test_gates.py
python tools/review.py
```

The last command runs in a Git checkout and checks indexed content. Stage intended edits before running it. New paths are ignored by default. Review the staged diff manually as well. The automated checks cannot decide whether a free-text passage contains sensitive information. Do not publish the work directory or add notebook outputs.

## Check the three H&E fields

The source is [FFPE Human Breast with Pre-designed Panel](https://www.10xgenomics.com/datasets/ffpe-human-breast-with-pre-designed-panel-1-standard), a Xenium In Situ Gene Expression dataset analyzed with Xenium Onboard Analysis 1.0.2, 10x Genomics (January 22, 2023). The example images and measurements are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I cropped three fields from the registered IDC slide and saved the native RGB values as lossless PNGs. I summed the three marker counts over whole cells whose polygons intersect each field.

I matched these locations to development patches from CAMEO-Breast slide `TENX95`. All 280 gene totals and the number of intersecting cells agreed in each example. The public crops are from the original 10x slide. The processed CAMEO images differ slightly in pixel values. The examples were selected to illustrate the target range and do not estimate performance.

To check the public examples independently, use the analysis environment from step 2. Download the [registered H&E OME-TIFF](https://cf.10xgenomics.com/samples/xenium/1.0.2/Xenium_V1_FFPE_Human_Breast_IDC/Xenium_V1_FFPE_Human_Breast_IDC_he_image.ome.tif) and the [IDC output bundle](https://s3-us-west-2.amazonaws.com/10x.files/samples/xenium/1.0.2/Xenium_V1_FFPE_Human_Breast_IDC/Xenium_V1_FFPE_Human_Breast_IDC_outs.zip). Place the TIFF, `cell_boundaries.parquet` and `cell_feature_matrix.h5` in `.work/idc`. No CAMEO access or GPU is needed for this check.

```bash
.analysis/bin/python tools/verify_gallery.py \
  .work/idc/Xenium_V1_FFPE_Human_Breast_IDC_he_image.ome.tif .work/idc
```

The [verification script](../tools/verify_gallery.py) reads the native slide tiles, compares every RGB value with the README images, intersects polygons and checks the marker counts against the source matrix. Coordinates are zero-based top-left pixels.
