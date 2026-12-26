# What survived the second cohort?

## The prediction unit

I used a square of tissue rather than a single cell as the prediction unit. A field contains 1–200 valid cells. For the target, I summed CD3E, CD3G and TRAC counts, divided by the number of valid cells and applied `log1p`. All three genes were excluded before drawing predictor masks. A target of zero is valid.

The mask seeds were 17, 29 and 43. Each retained 69 of 277 eligible genes. I transformed predictor means with `log1p` and estimated centering and scaling from training rows. The outcome is a measured marker score. It does not directly count T cells.

## Before fitting

Gene order was the first problem. I matched unique count vectors across cells with corresponding coordinates, checked the resulting panel against the upstream gene file identity, then checked the mapping against source matrices for all seven slides. A column name alone would have been a weak check.

Image orientation also varied by slide. I compared eight rotations and reflections using nuclear stain at supplied centroids and checked orientation consistency across alternating subsets. I sampled 512 niches per slide, keeping the earlier pilot rows out. Replicates and add-on sections always stay with their patient.

## Four development patients

Each outer fold held out one patient. For each mask I compared linear Ridge with a linear plus random Fourier feature model at four penalties each. I selected the model by equal-patient MAE on the three inner validation patients. Image ensembles used three independent seeds. I used the same train-only target scaling for both modalities in each split.

An exploratory sweep compared frozen features, ranks 4, 8 and 16, and learned fusion gates. One patient's improvement accounted for much of the apparent benefit. Another, with low observed scores, had consistent image overprediction. The table in the README uses the later rank-8 repeatability experiment. Selecting the best exploratory rank would change the question.

Repeated training initially produced different predictions. In a controlled backward-pass test, automatic attention produced different gradients with the inputs and weights held fixed. I switched to eager attention and deterministic algorithms, and repeated five fits in reverse order in another process. All six epoch losses, tensor fingerprints and prediction bytes matched for each repeat on the tested system. This check does not establish the cause of every earlier difference or guarantee identical results across devices.

## External transfer

I fixed [the protocol](../morphoniche/protocol.txt) after checking metadata and morphology and before scoring external expression. This was an internal plan. Its relative links refer to private work products created by a full run.

The 19 breast sections map to 17 candidate patients. Local geometric signatures and exact patch comparisons found no overlap with the source material. These screens cannot establish patient independence with certainty. Five NDPI sections had insufficient spatial support. One CZI section exceeded the 6.8 µm residual threshold. The retained sample covers 13 patients and six scans. Registration may favor easier specimens.

I used nonoverlapping fields in Xenium coordinates. An intersecting polygon contributes the whole cell's counts. A boundary cell can therefore contribute to adjacent fields. The 6,601 fields are not independent replicates.

For each gene mask, I chose the family and penalty using four source-only folds and refit on all source patients. The image ensemble was also refit on all source patients. No external recalibration or model selection entered the results. The primary comparison averaged masks within section, sections within patient and patients equally. I resampled paired patient gains 10,000 times with seed 6017. This interval is conditional on the observed patients and fitted models. It does not account for all sources of variation, including shared scans.

## Why I kept both error and ranking

| Patient-balanced mean on the original log scale | Score |
|---|---:|
| Observed | 0.250 |
| Genes | 0.400 |
| Image | 0.591 |
| Fixed 10% image blend | 0.420 |

With a 10% image contribution, correctly paired fields beat 32 within-section reassignments by 0.00639 MAE on average. Spearman ρ rose from 0.6045 to 0.6148 compared with genes alone. Yet the image branch pushed an already high estimate further from the observations.

The uncertainty rule used an image weight of `0.10 / (1 + (spread / scale)²)`. Spread is the sample standard deviation across three image seeds. For external scoring the scale is the mean of four source held-out median spreads. The average image weight fell to 4.89%. Three models can agree on a biased estimate, so this rule has no direct measure of a shared offset.

A useful follow-up would specify a source-only calibration method and test it on a fresh cohort. The present external results have already informed that hypothesis.
