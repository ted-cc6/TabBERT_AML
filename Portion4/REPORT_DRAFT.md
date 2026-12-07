# Does BERT-style pretraining help detect money laundering when labels are scarce?

**Working draft — evidence from the November 30 repository snapshot; Experiment B and transaction-level confidence intervals pending.**

## Introduction
Confirmed money-laundering labels are scarce, while transaction histories are abundant. We investigate whether representations learned by masked transaction-field prediction can support detection under limited supervision. We compare tabular models using engineered features, tabular models augmented with pretrained embeddings, and a fine-tuned hierarchical transformer. We also examine whether masked reconstruction provides a label-free anomaly ranking and whether masking granularity and elapsed-time tokens matter.

## Related work
TabBERT (Padhi et al., 2021, arXiv:2011.01843) and FATA Trans (Zhang et al., 2023, arXiv:2310.13818) motivate masked modeling of sequential tabular data. AMLworld (Altman et al., 2023, arXiv:2306.16424) provides the synthetic benchmark. Multi-GNN (Egressy et al., 2024, arXiv:2306.11586) is a graph-based reference with a reported HI-Small minority F1 of 68.16% for Multi-PNA. The team’s verified reference table (`Portion3/REFERENCE_NUMBERS.md`) records additional results; graph context, temporal partition and threshold conventions prevent direct comparison.

## Data and method
We use HI-Small (5,078,345 synthetic transactions, 5,177 labeled laundering, 515,088 accounts). Main partitions comprise Sep 1–6 (3,248,921 transactions, 2,530 positive), Sep 7–8 (965,524, 1,036 positive) and Sep 9–10 (862,792, 956 positive). The 1,108 later rows are excluded from headline analysis because 655 are positive. Each target is the sender's transaction, with a causal window of up to 32 sender/receiver account events ending at that target. Feature vocabularies and quantization are fit on train only. The hierarchical encoder uses six token fields, four sequence layers and a 256-dimensional hidden representation (about 4.29M parameters). The main configuration masks individual fields during training; alternative configurations mask whole transactions or omit time gaps. Fine-tuning uses class-weighted BCE and validation average precision for early stopping. The LightGBM comparator uses 21 engineered features, with a second version adding the 256-dimensional target embedding.

## Evaluation
We use positive-class F1 at a validation-selected threshold, average precision (AP) and precision/recall at top 0.5% and 1% alert budgets. Training subsets are nested and class-stratified; the 1%, 2%, 5%, 20% and 100% fractions contain 26, 51, 127, 506 and 2,530 positives. The 2% condition is included because the 1% condition has fewer than 30 positives. Scores are evaluated at transaction level; a retrospective sender-account aggregation is secondary. Report mean and sample SD across seeds. Per-run 95% IID transaction-bootstrap confidence intervals are pending the score exports. The AP no-skill reference on test is 956/862,792 = 0.001108.

## Results: Experiment A
![Label efficiency](outputs/figure1_label_efficiency.png)

Mean test F1 (sample SD across three seeds):

| Labels | LightGBM features | LightGBM + embeddings | Fine-tuned encoder |
|---:|---:|---:|---:|
| 1% | 0.0448 ± 0.0369 | 0.0549 ± 0.0231 | 0.3726 ± 0.1284 |
| 2% | 0.0262 ± 0.0082 | 0.0688 ± 0.0336 | 0.4932 ± 0.0472 |
| 5% | 0.0198 ± 0.0071 | 0.0658 ± 0.0030 | 0.4988 ± 0.0080 |
| 20% | 0.0230 ± 0.0008 | 0.0419 ± 0.0225 | 0.5549 ± 0.0165 |
| 100% | 0.0204 ± 0.0094 | 0.0429 ± 0.0132 | 0.5937 ± 0.0040 |

The fine-tuned encoder leads at all label fractions, reaching mean AP 0.2931 at 1% and 0.5388 at 100%. Frozen embeddings improve AP over the feature-only model at every tested fraction, but their absolute AP remains below 0.02. Their largest absolute gain is not necessarily at the smallest fraction and the gain persists at 100%; H1's predicted concentration at low labels is therefore not clearly supported. The strong fine-tuned performance is not a causal estimate of pretraining benefit because there is no randomly initialized encoder control. The low-label 1% fine-tuning estimate is particularly unstable (F1 SD 0.1284).

## Results: Experiment B (pending)
Three Isolation Forest runs give mean AP 0.001738 and recall at 1% budget 0.007322 (7 of 956 positive transactions). Portion 2 reports raw reconstruction validation AP 0.0113 for seed 42; this is validation only, not a test result. Complete three-seed reconstruction, compare raw and normalized scores with Isolation Forest on the same test transactions, and inspect per-typology recall. The ranking uses no labels, but any F1 threshold chosen using validation labels must be identified as calibrated rather than strictly zero-shot. Do not declare H2 supported or rejected until analysis is run.

## Results: Experiment C

| 5% checkpoint | Fine-tuned AP | Fine-tuned F1 | Embedding LightGBM AP |
|---|---:|---:|---:|
| Main | 0.4157 | 0.4988 | 0.0163 |
| Whole-transaction masking | 0.4308 | 0.5285 | 0.0146 |
| No time gap | 0.3647 | 0.4397 | 0.0203 |

Whole-transaction masking has a higher observed mean F1 and AP for fine-tuning, but a lower AP for the frozen-embedding pipeline. Removing time gaps reduces fine-tuned performance while raising embedding LightGBM AP. These point estimates give mixed support for H3; uncertainty and the single ablation pretraining seed preclude a strong conclusion about superiority. Compare ablation runs to main seed 42 descriptively as well as pooled main results; ablation runs share a checkpoint, so downstream-seed variability does not measure pretraining-seed variability.

## Error and cost analysis (pending)
Use the generated top-50 false-positive samples and all missed positives at the 1% budget. Characterize recurring payment formats, currencies, account activity and typologies, comparing with the underlying distribution rather than inferring causation from isolated examples. Portion 3 reports pass-through enrichment but diagnostic model results are mixed and the 100% fairness comparison did not reproduce; do not present it as a confirmed result. The committed `runtime_s` values are per-run measurements from Portion 3, not standalone inference throughput. Obtain actual pretraining time, reconstruction scoring time and inference throughput on named hardware before submission.

## Limitations
1. Synthetic, short-duration benchmark with extreme imbalance and artificial temporal behavior; transfer to real institutions is unknown. The unusual tail is excluded and must not be silently pooled with main test data.
2. Sender-only causal histories lack network topology and can miss multi-account patterns; timestamp ties use source row order, not known within-minute ordering.
3. Typology analysis covers only tagged positives; untagged positives remain positives for overall metrics. Test transactions are correlated within accounts and laundering episodes, potentially making IID bootstrap intervals optimistic.
4. The randomly initialized transformer control is absent. The fine-tuned transformer versus feature-only LightGBM comparison changes architecture and features as well as pretraining. Frozen-embedding comparisons more directly test the utility of adding the learned representation, not its advantage over an untrained representation of the same architecture.
5. The engineered-feature and rules baselines may be weak (hub-dominated thresholds, limited graph context); alternative feature sets and capacity-matched controls would strengthen conclusions. At the smallest label fraction, estimates are unstable.
6. Ablations use one pretrained seed apiece and three downstream seeds. They do not fully characterize pretraining variance. Different graph-model splits and threshold choices prevent direct ranking against published F1 results.
7. If activity normalization uses validation scores, this assumes unlabeled validation traffic is available. Activity groups based on transaction-weighted causal counts may be hub-dominated. F1 thresholds are label-calibrated, even for unsupervised rankers.

## Conclusion (provisional)
On this synthetic benchmark, the fine-tuned pretrained encoder is much more effective than the evaluated tree baselines at all training-label fractions; frozen embeddings yield smaller improvements in AP. The design ablations are mixed. These results establish the usefulness of the evaluated encoder pipeline, not the isolated causal effect of self-supervised pretraining. Complete the reconstruction experiment, error review, uncertainty estimates, and cost measurements before finalizing the conclusion.
