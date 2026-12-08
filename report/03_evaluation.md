## 3. Model Training and Evaluation — Comparative Evaluation

### 3.1 Evaluation objectives and protocol

We evaluated two complementary problems: supervised transaction classification under limited label availability (Experiment A) and label-free anomaly ranking using masked transaction-field reconstruction (Experiment B). We additionally examined the effects of masking granularity and elapsed-time information on downstream classification (Experiment C). The common evaluation pipeline enables comparisons on identical transactions across the pretrained encoder, LightGBM models, and unsupervised baselines.

The AMLworld HI-Small benchmark has an extreme class imbalance. The chronological training, validation, and test partitions contain 3,248,921, 965,524, and 862,792 transactions, respectively, with 2,530, 1,036, and 956 positive transactions. The main test prevalence is therefore 0.1108%. An additional 1,108 tail transactions, of which 655 are positive, are excluded from the primary evaluation because their prevalence differs substantially from the main chronological partitions.

Our primary ranking metric is **average precision (AP)**, calculated as the recall-weighted mean of precision along the precision–recall curve rather than trapezoidal PR area. A random ranking has a population-level AP reference approximately equal to test prevalence (0.001108). We also report positive-class F1 at the threshold maximizing F1 on the validation split, and precision and recall at alert budgets of 0.5% and 1% of scored transactions. These budgets represent the number of transactions that could be referred for review; on the main test set they correspond to 4,314 and 8,628 alerts, respectively. Scores are aligned one-to-one by transaction identifier and split, and ties at budget boundaries are resolved in the original window-index order.

Results are summarized as means and sample standard deviations across three seeds (42, 43, and 44), except for the deterministic rules baseline. For each of the 67 runs, we also computed 95% percentile confidence intervals for AP, F1, and precision and recall at both budgets using 1,000 IID test-transaction bootstrap replicates. The validation-selected decision threshold remains fixed during resampling. These intervals quantify test-sample uncertainty conditional on an already fitted model; between-seed standard deviations capture a different source of variability. The final evaluation includes 402 metric intervals with no missing score files reported by the analysis pipeline. Previously logged AP, F1, and 1%-budget metrics were checked against the exported scores for consistency.

### 3.2 Experiment A: Label efficiency in supervised classification

We compared three competing classifiers:

- **LightGBM (features):** gradient-boosted trees using 21 engineered transaction and causal account-history features.
- **LightGBM (features + embeddings):** the same feature-based approach augmented with a frozen 256-dimensional representation from the pretrained hierarchical transaction encoder.
- **Fine-tuned encoder:** the pretrained transformer optimized directly for binary laundering classification using class-weighted binary cross-entropy and validation AP for early stopping.

Training-label fractions were 1%, 2%, 5%, 20%, and 100%. The corresponding nested, class-stratified subsets contained 26, 51, 127, 506, and 2,530 positive training transactions. All approaches were evaluated on the full common test partition; reducing the training-label fraction did not reduce the test set.

**Table A1. Test average precision (mean ± sample SD across three seeds).**

| Training labels | Positive labels | LightGBM features | LightGBM + embeddings | Fine-tuned encoder |
|---:|---:|---:|---:|---:|
| 1% | 26 | 0.0081 ± 0.0063 | 0.0121 ± 0.0039 | 0.2931 ± 0.0974 |
| 2% | 51 | 0.0075 ± 0.0039 | 0.0172 ± 0.0122 | 0.4221 ± 0.0676 |
| 5% | 127 | 0.0065 ± 0.0021 | 0.0163 ± 0.0027 | 0.4157 ± 0.0160 |
| 20% | 506 | 0.0092 ± 0.0016 | 0.0148 ± 0.0080 | 0.4851 ± 0.0130 |
| 100% | 2,530 | 0.0088 ± 0.0038 | 0.0182 ± 0.0043 | 0.5388 ± 0.0045 |

**Table A2. Positive-class test F1 (mean ± sample SD across three seeds).**

| Training labels | Positive labels | LightGBM features | LightGBM + embeddings | Fine-tuned encoder |
|---:|---:|---:|---:|---:|
| 1% | 26 | 0.0448 ± 0.0369 | 0.0549 ± 0.0231 | 0.3726 ± 0.1284 |
| 2% | 51 | 0.0262 ± 0.0082 | 0.0688 ± 0.0336 | 0.4932 ± 0.0472 |
| 5% | 127 | 0.0198 ± 0.0071 | 0.0658 ± 0.0030 | 0.4988 ± 0.0080 |
| 20% | 506 | 0.0230 ± 0.0008 | 0.0419 ± 0.0225 | 0.5549 ± 0.0165 |
| 100% | 2,530 | 0.0204 ± 0.0094 | 0.0429 ± 0.0132 | 0.5937 ± 0.0040 |

![Average precision by training-label fraction](../Portion4/outputs_final/figure1b_label_efficiency_ap.png)

*Figure A1. Average precision as a function of available training labels. Error bars indicate one between-seed sample standard deviation.*

![Positive-class F1 by training-label fraction](../Portion4/outputs_final/figure1_label_efficiency.png)

*Figure A2. Positive-class F1 as a function of available training labels. The horizontal axis uses a logarithmic scale.*

The fine-tuned encoder achieved the highest mean AP and F1 at every label fraction. With only 1% of the training labels, it achieved AP of 0.2931 and F1 of 0.3726, exceeding both LightGBM comparators even when they used all available labels. At 100% supervision, the encoder achieved AP of 0.5388 and F1 of 0.5937. Performance was less stable at 1%, where only 26 positive examples were available and the F1 standard deviation was 0.1284. AP was slightly higher at 2% than at 5%, illustrating that the observed learning curve is not strictly monotonic.

Frozen embeddings improved mean AP relative to engineered features alone at every fraction, although the resulting AP remained below 0.02. The improvement was not concentrated at the smallest label fraction: it persisted at 100%, and the largest absolute AP gain occurred at 5%. The findings therefore support the utility of the learned representation but do not establish that its incremental advantage is greatest when supervision is most scarce.

At 5% supervision, the fine-tuned encoder recovered an average of 62.73% of positive test transactions within the top 1% of scores, compared with 38.39% for embedding-augmented LightGBM and 15.45% for feature-only LightGBM. The corresponding mean alert precision values were 6.95%, 4.25%, and 1.71%. Reducing the budget to 0.5% yielded 56.35% recall and 12.49% precision for the fine-tuned encoder. These findings illustrate the operational trade-off between coverage and review workload. At full supervision the encoder recovered 77.86% of positive transactions at the 1% budget, with 8.63% precision.

![Precision–recall curves at 5% supervision](../Portion4/outputs_final/figure2_pr_5pct.png)

*Figure A3. Precision–recall curves for the main supervised configurations at 5% supervision, averaged over a fixed recall grid across seeds. Shaded regions represent one between-seed standard deviation; the dotted line indicates test prevalence.*

The seed-42 fine-tuned model at 5% supervision had AP of 0.3992 (95% bootstrap CI: 0.3626–0.4366), F1 of 0.4965 (0.4648–0.5274), and recall at the 1% budget of 0.6182 (0.5847–0.6471). These intervals are illustrative of the uncertainty analysis; all run-level intervals are available in `../Portion4/outputs_final/table_per_run_with_ci.csv`.

The results demonstrate strong performance of the evaluated pretrained-and-fine-tuned pipeline, but the comparison with LightGBM changes model architecture and training procedure as well as the representation. Because the study lacks a randomly initialized transformer trained under otherwise identical conditions, it cannot isolate the causal contribution of self-supervised pretraining.

### 3.3 Experiment B: Unsupervised anomaly ranking

We tested whether the masked-field prediction objective could serve a second purpose beyond representation learning: identifying suspicious transactions without using laundering labels to train the anomaly ranker. The raw reconstruction score sums the negative log-likelihoods (NLLs) of the five reconstructed transaction fields. A higher score indicates that the observed fields were less predictable under the pretrained model.

Raw reconstruction difficulty may also depend on the amount of preceding account activity. To account for this, we fitted two transaction-weighted activity cutpoints (7 and 26 prior events) on the training split and assigned transactions to three groups using the causal `prior_events_total` feature. Within each group, we standardized reconstruction NLL using the mean and population standard deviation of the unlabeled validation scores:

$$
z_i = \frac{\mathrm{NLL}_i - \mu_{g(i)}}{\sigma_{g(i)}}.
$$

The resulting calibration was frozen before test evaluation. Empty or constant groups use global validation statistics as a fallback. No test statistics or laundering labels are required to compute the normalized ranking. However, F1 for all rankers is evaluated using a threshold selected with validation labels and should therefore be interpreted as retrospectively calibrated F1, not fully label-free deployment performance.

**Table B1. Unsupervised and rules-based transaction-level comparisons. Mean ± sample SD across seeds where applicable.**

| Method | AP | F1 (calibrated) | Precision@0.5% | Recall@0.5% | Precision@1% | Recall@1% |
|---|---:|---:|---:|---:|---:|---:|
| Rules | 0.00176 | 0.00420 | 0.00139 | 0.00628 | 0.00127 | 0.01151 |
| Isolation Forest | 0.00174 ± 0.00003 | 0.00442 ± 0.00009 | 0.00085 ± 0.00013 | 0.00384 ± 0.00060 | 0.00081 ± 0.00000 | 0.00732 ± 0.00000 |
| Raw reconstruction | 0.00438 ± 0.00040 | 0.01150 ± 0.00195 | 0.00641 ± 0.00149 | 0.02894 ± 0.00673 | 0.00688 ± 0.00134 | 0.06206 ± 0.01212 |
| Activity-normalized reconstruction | 0.00475 ± 0.00026 | 0.01421 ± 0.00160 | 0.00757 ± 0.00128 | 0.03417 ± 0.00576 | 0.00827 ± 0.00082 | 0.07462 ± 0.00742 |

The normalized reconstruction model achieved the strongest transaction-level performance among the evaluated label-free rankers. Its mean AP of 0.004747 was 2.73 times that of Isolation Forest (0.001738) and approximately 4.28 times the test prevalence. At the 1% alert budget, normalized reconstruction recovered an average of 71.3 of the 956 positive transactions (7.46%), compared with seven (0.73%) for Isolation Forest and eleven (1.15%) for the rules baseline. Raw reconstruction also outperformed these baselines, with AP of 0.004379 and recall of 6.21% at the same budget.

Despite these relative gains, absolute performance remains poor: the normalized reconstruction model's precision at the 1% budget was only 0.83%. Its role is therefore better understood as a candidate supplementary signal or cold-start ranker than a replacement for supervised classification.

#### Effect of activity normalization

To isolate the effect of normalization on the same fitted reconstruction model, we used a paired bootstrap: for each seed, the same 1,000 resampled sets of test transactions were evaluated using raw and normalized scores. The following intervals describe the difference (normalized minus raw), not the individual model's uncertainty.

**Table B2. Paired metric differences and 95% percentile bootstrap intervals.**

| Seed | Δ AP (95% CI) | Δ F1 (95% CI) | Δ Recall@1% (95% CI) |
|---:|---:|---:|---:|
| 42 | +0.000404 (+0.000196, +0.000632) | +0.001863 (+0.000619, +0.003018) | +0.009414 (-0.001019, +0.019903) |
| 43 | +0.000213 (-0.000028, +0.000458) | +0.003095 (+0.000431, +0.005759) | +0.009414 (-0.002033, +0.018596) |
| 44 | +0.000486 (+0.000264, +0.000755) | +0.003157 (+0.001653, +0.004584) | +0.018828 (+0.008163, +0.030931) |

Normalization increased the observed AP, F1, and recall at 1% for all three seeds. The paired 95% intervals excluded zero for AP in two seeds, calibrated F1 in all three, and recall at 1% in one seed. Thus, the direction of improvement was consistent, but evidence for an improvement at a fixed review budget was less robust than for calibrated F1. These intervals are descriptive and unadjusted for multiple comparisons.

### 3.4 Experiment C: Pretraining design ablations

At 5% supervision, we compared the main field-level masking objective with whole-transaction masking and with a variant omitting elapsed-time tokens. Both the fine-tuned encoder and the frozen-embedding LightGBM pipeline were evaluated.

**Table C1. Design ablations at 5% supervision (mean ± sample SD).**

| Pretraining variant | Fine-tuned AP | Fine-tuned F1 | Embedding LightGBM AP | Embedding LightGBM F1 |
|---|---:|---:|---:|---:|
| Field masking (main) | 0.4157 ± 0.0160 | 0.4988 ± 0.0080 | 0.0163 ± 0.0027 | 0.0658 ± 0.0030 |
| Whole-transaction masking | 0.4308 ± 0.0079 | 0.5285 ± 0.0215 | 0.0146 ± 0.0033 | 0.0583 ± 0.0134 |
| No elapsed-time token | 0.3647 ± 0.0087 | 0.4397 ± 0.0312 | 0.0203 ± 0.0041 | 0.0809 ± 0.0113 |

Whole-transaction masking produced higher fine-tuned AP and F1 than the main configuration, but lower AP and F1 for embedding-augmented LightGBM. Removing elapsed-time tokens reduced fine-tuned AP from 0.4157 to 0.3647 and F1 from 0.4988 to 0.4397, while improving the embedding-based classifier's AP and F1. Moreover, the main fine-tuned model achieved the highest observed recall at a 1% alert budget (62.73%, versus 59.94% for whole-transaction masking and 61.58% without time tokens), despite its lower F1 than the whole-masking variant.

The effects of the design choices therefore depend on the downstream learning strategy and operating metric. The ablation variants use one pretrained checkpoint each (seed 42) with three downstream seeds, whereas the main results span multiple pretrained checkpoints. The observed differences should not be interpreted as definitive estimates of the effect of masking granularity or time tokens across pretraining runs.

### 3.5 Error analysis and secondary account-level evaluation

#### Laundering typologies

We examined recall at a 1% transaction alert budget for the eight available tagged laundering typologies. Of the 956 positive test transactions, 585 have typology tags and 371 are untagged. Untagged positives remain part of all overall evaluation metrics.

![Recall by laundering typology at the 1% alert budget](../Portion4/outputs_final/figure3_typology.png)

*Figure B1. Mean recall by tagged typology for activity-normalized reconstruction and Isolation Forest.*

Normalized reconstruction recovered 19.49% of tagged FAN-OUT positives, 13.64% of SCATTER-GATHER positives, and 10.50% of GATHER-SCATTER positives, on average. Recall was much lower for BIPARTITE (0.76%) and FAN-IN (0.58%). Isolation Forest recovered no tagged positives at this budget in any seed, although it recovered seven untagged positives per run. Normalized reconstruction recovered 15 untagged positives per run. These results suggest that reconstruction captures some transaction signatures associated with specific typologies, but remains limited for other patterns; graph-aware features would be a natural direction for improvement.

#### False-positive activity profiles

We compared the 50 highest-ranked negative transactions from raw and normalized reconstruction for each seed. These are diagnostic false-positive samples, not necessarily the complete set of false alerts at a particular operating threshold.

| Seed | Median prior events (raw → normalized) | Median events in preceding 24 h (raw → normalized) | Median preceding event gap, minutes (raw → normalized) |
|---:|---:|---:|---:|
| 42 | 46 → 65 | 5 → 8 | 820 → 47.5 |
| 43 | 51 → 62 | 5 → 7 | 546 → 32 |
| 44 | 49.5 → 68.5 | 6 → 9 | 224 → 11.5 |

Across all three seeds, activity normalization shifted the top-ranked negatives toward accounts with more prior activity and much shorter preceding event gaps. For example, in seed 42 the median preceding gap decreased from 820 to 47.5 minutes. This indicates a consistent change in the composition of the highest-ranked errors, rather than a simple elimination of false positives. Without comparison to the full negative population or manual case adjudication, these descriptive profiles cannot establish that activity is a causal source of prediction error.

#### Retrospective sender-account aggregation

As a secondary analysis, we aggregated transaction scores to the sender-account level separately within each split. Each account received the maximum score of its evaluated outgoing transactions and was labeled positive if any such transaction was labeled laundering. The test set contains 215,217 scored sender accounts, 713 of which are positive.

**Table D1. Secondary sender-account metrics (means across seeds; supervised models at 5% labels).**

| Method | AP | F1 (calibrated) | Recall@1% of accounts |
|---|---:|---:|---:|
| LightGBM features | 0.0082 | 0.0203 | 0.0500 |
| LightGBM + embeddings | 0.0242 | 0.0790 | 0.1468 |
| Fine-tuned encoder | 0.4386 | 0.5042 | 0.5358 |
| Rules | 0.0072 | 0.0178 | 0.0379 |
| Isolation Forest | 0.0184 | 0.0622 | 0.1010 |
| Raw reconstruction | 0.0101 | 0.0237 | 0.0416 |
| Normalized reconstruction | 0.0128 | 0.0295 | 0.0570 |

The fine-tuned encoder continued to lead among the supervised classifiers. However, the ordering of the unsupervised approaches changed: Isolation Forest exceeded both reconstruction variants at the account level, with AP of 0.0184 and recall at a 1% account budget of 10.10%. Normalization still improved on raw reconstruction at the account level. This reversal is important: transaction-level performance cannot be assumed to transfer directly to account-level investigations. The retrospective maximum-score aggregation uses all scored outgoing transactions within a split; it is not a streaming alert policy and does not include receiver-only accounts.

### 3.6 Context, reproducibility, and computational considerations

Published graph-based AMLworld HI-Small results in the project's reference table include minority-class F1 of 62.86% for graph-feature preprocessing (GFP) with LightGBM and 68.16% for Multi-PNA (Altman et al., 2023; Egressy et al., 2024). These provide useful context but are not directly comparable with our 59.37% full-label fine-tuned result: graph access, partitioning, and threshold conventions differ. They are not treated as head-to-head competitors or evidence of relative superiority.

The evaluation code, final aggregate tables, per-run confidence intervals, paired differences, precision–recall curves, and error samples are included in `Portion4/` and `Portion4/outputs_final/`. Reconstruction analysis timings exclude the original model scoring/export costs. The logged run times do not provide a controlled comparison of end-to-end inference throughput, memory use, or hardware-normalized training cost. We therefore do not infer deployment efficiency from those measurements.

The central empirical finding is that the fine-tuned sequential encoder substantially outperformed the evaluated feature-based alternatives under scarce supervision. The secondary finding is that the same masked-modeling objective produces a useful, though weak in absolute terms, transaction-level anomaly score. The results also show that model selection should depend on the actual unit of investigation and available review budget.
