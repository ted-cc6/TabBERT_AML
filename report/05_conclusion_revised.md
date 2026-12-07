# 5. Conclusion

## 5.1 What the experiments found

The project asked three questions. Does self-supervised pretraining improve laundering detection when labels are scarce (RQ1)? Can the encoder's reconstruction error flag laundering without labels (RQ2)? Do the masking scheme and the time-gap token change downstream results (RQ3)? The results show a substantial advantage for the pretrained, fine-tuned encoder, modest gains from frozen embeddings, useful but limited zero-shot reconstruction signal, and mixed effects from the pretraining ablations.

**RQ1, label efficiency.** The fine-tuned encoder is the strongest supervised method at every label fraction. Table 5.1 gives mean test average precision (AP), the precision–recall summary metric used throughout the evaluation. At 1% labels, with only 26 positive training examples, the encoder reaches 0.2931 AP against 0.0081 for LightGBM on engineered features; at 5%, it reaches 0.4157 against 0.0065; and at 100%, it reaches 0.5388 against 0.0088. Even the encoder trained with 1% of labels outperforms both LightGBM comparators trained with all available labels. Frozen embeddings improve mean AP over the feature baseline at every fraction, but never lift it above 0.02.

**Table 5.1. Test AP by method and training-label fraction (mean over three seeds).**

| Method | 1% | 2% | 5% | 20% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM, 21 features | 0.0081 | 0.0075 | 0.0065 | 0.0092 | 0.0088 |
| LightGBM + embeddings | 0.0121 | 0.0172 | 0.0163 | 0.0148 | 0.0182 |
| Fine-tuned encoder | 0.2931 | 0.4221 | 0.4157 | 0.4851 | 0.5388 |

The encoder also achieves mean positive-class F1 of 0.3726, 0.4988 and 0.5937 at 1%, 5% and 100% supervision, respectively. At 5% labels, reviewing the highest-scoring 1% of test transactions recovers 62.73% of laundering transactions at 6.95% precision; at full supervision, recall at the same review budget rises to 77.86%.

H1 predicted that pretrained embeddings would help most at 1% and 5% and that the gap would shrink or disappear at 100%. The data does not support that pattern: the embedding-plus-LightGBM advantage persists at full supervision and its relative gain over the feature baseline is greater at 100% than at 1%. The fine-tuned encoder's absolute AP advantage over the feature baseline is also larger at 100% than at 1%. The narrower conclusion is that the pretrained-and-fine-tuned sequence model is highly effective relative to the tested comparators, including under scarce supervision. However, without a capacity-matched, randomly initialized transformer trained under the same protocol, these experiments cannot isolate the causal contribution of pretraining itself.

**RQ2, zero-shot anomaly detection.** The completed Experiment B shows that masked-field reconstruction provides a label-free ranking signal. The raw reconstruction score sums the negative log-likelihoods of the reconstructed fields. Activity normalization then standardizes this aggregate score within groups defined by the sender's prior event count, using unlabeled validation statistics frozen before test evaluation. This improves the observed transaction-level performance across all three seeds.

**Table 5.2. Test performance of unsupervised and rules-based rankers (mean over three seeds, except deterministic rules).**

| Method | AP | Calibrated F1 | Precision@1% | Recall@1% |
| --- | ---: | ---: | ---: | ---: |
| Rules | 0.001755 | 0.004205 | 0.13% | 1.15% |
| Isolation Forest | 0.001738 | 0.004422 | 0.08% | 0.73% |
| Raw reconstruction | 0.004379 | 0.011503 | 0.69% | 6.21% |
| Activity-normalized reconstruction | 0.004747 | 0.014209 | 0.83% | 7.46% |

Normalized reconstruction achieves approximately 2.73 times the AP of Isolation Forest and recovers roughly ten times as many positive transactions at a 1% review budget. Its AP is also approximately 4.28 times the random-ranking reference of 0.001108. Paired bootstrap comparisons of normalized and raw reconstruction exclude zero for the F1 improvement in all three seeds, for AP in two seeds, and for recall at the 1% budget in one seed. The results therefore support a consistent observed benefit from normalization, with stronger evidence for calibrated F1 than for fixed-budget recall. F1 thresholds are selected using validation labels, even though the reconstruction ranking itself does not require laundering labels.

The typology results qualify H2, which predicted that reconstruction would capture bursty amounts while missing cycles and scatter-gather patterns. At the 1% review budget, normalized reconstruction achieves mean recall of 19.49% for fan-out, 13.64% for scatter-gather, 10.50% for gather-scatter and 7.88% for cycles, but only 0.76% for bipartite and 0.58% for fan-in. Isolation Forest captures no tagged positives across the eight typologies at this budget, although it detects untagged positives. Reconstruction is therefore selective, but scatter-gather is among its better-performing typologies, contrary to the predicted weakness. Typology-level recall alone does not establish that amount bursts cause the observed detections.

The ranking also changes with the unit of investigation. When transaction scores are aggregated by maximum score over each sender's outgoing transactions, Isolation Forest outperforms normalized reconstruction (mean account-level AP of 0.0184 versus 0.0128 and recall at the top 1% of accounts of 10.10% versus 5.70%). Reconstruction's transaction-level advantage does not automatically transfer to account screening. Moreover, its transaction-level precision remains below 1% at the 1% review budget. RQ2 is thus answered affirmatively in the limited sense that reconstruction provides useful anomaly-ranking signal relative to the tested baselines, not that it is sufficient for standalone AML detection.

**RQ3, ablations.** Whole-transaction masking improves mean fine-tuned AP at 5% labels (0.4308 against 0.4157) and F1 (0.5285 against 0.4988), so the hypothesized advantage of field-level masking is not supported by these metrics. However, field-level masking retains higher mean recall at the 1% review budget (62.73% against 59.94%) and higher AP for embedding-augmented LightGBM (0.0163 against 0.0146). Removing the time-gap token reduces fine-tuned AP to 0.3647 and F1 to 0.4397, but improves embedding-plus-LightGBM AP to 0.0203. The time-gap half of H3 is therefore supported for the fine-tuned encoder's AP and F1, not for the frozen-embedding pipeline. The ablation checkpoints use one pretraining seed each with three downstream seeds, limiting the extent to which these differences can be attributed to the design choices rather than checkpoint variability.

The completed evaluation covers 67 runs, with 402 run-level 95% bootstrap confidence intervals and nine paired-bootstrap comparisons. No score files are missing from the final analysis.

## 5.2 Why the encoder wins

The pass-through diagnostic offers the clearest evidence of a possible mechanism. In validation, 47% of positives
contain a received event with the target's amount bucket in the last five events, against 7%
of negatives. The encoder captures 83% of those pass-through positives in the top 1,000 rows
and 94% in the top 1%; the other 548 positives are captured at 13% and 37%. The 21
engineered features average amounts over 24 hours by currency and cannot express the ordered
match. A LightGBM with 14 hand-made sequence features reaches 0.0151 validation AP at 5%
labels, still about 28 times below the encoder. The account's own laundering history is the
strongest simple signal (0.0723 validation AP with all train labels, 0.0127 with 5%),
and it still trails the encoder at 5% by a wide margin.

This diagnostic also exposes a major caveat. The pass-through pattern is a regularity of the AMLworld simulator. Real laundering may be less regular, and the encoder's advantage may shrink on real bank data. The findings are evidence of the encoder's ability to exploit sequential patterns in this simulation, rather than proof of a universally transferable laundering signature. The diagnostic is associational and does not establish that the model relies exclusively on pass-through matching.

## 5.3 Limitations

- **Synthetic data.** All results describe AMLworld, not real transactions. The generator's
  schemes and the pass-through signature are not guaranteed to transfer.
- **Short time span.** The main period is ten days, with a separate eight-day tail. Test covers two days and 956 positives, of which 585 have typology tags and 371 are untagged. Individual tagged groups are small. The unusually positive-heavy tail (655 positives among 1,108 transactions) is excluded from the headline metrics.
- **Calendar mix.** Train has one weekend, validation none, and test a Saturday. Weekend
  volume changes the laundering rate, so calendar composition may contribute to train-to-test differences independently of model quality.
- **Sender-side view.** Each transaction is scored from the sender's history only. Fan-in,
  cycle and parts of scatter-gather and bipartite are spread across accounts and are hard to
  see. A causal graph model could represent cross-account structure more directly, but its benefit remains to be tested under the same protocol.
- **Window memory.** The encoder sees 32 events, which for a busy account can cover minutes.
  The engineered features include seven-day counts and full account history, so the tabular
  baseline has a longer memory. The encoder's stronger result is consistent with the value of ordered sequence representations, but this comparison does not isolate sequence representation from memory length or model architecture.
- **Tokenisation loss.** Amounts are bucketed in native currency; the exact amount, the
  exchange rate, and within-bucket differences are invisible. Rare high buckets collapse in
  the embedding space (Figure 2.3 in Section 2). The top bucket also absorbs all values above
  the train maximum.
- **Label and split definition.** Labels are per transaction. The secondary account-level evaluation defines a positive sender as one with at least one labeled laundering transaction in the split and uses the maximum outgoing transaction score. The test contains 215,217 senders, of which 713 are positive. This is retrospective aggregation, not prospective account-level alerting. The time-based split does not hold out accounts, so it does not establish performance on unseen accounts.
- **Low-label instability.** The 1% subset has 26 positives and ranges from 0.194 to 0.389
  test AP across seeds. The 2% subset (51 positives) is steadier. All low-label cells
  should be read with their positive counts.
- **Attribution and uncertainty.** No randomly initialized transformer control isolates the contribution of pretraining. The 95% intervals use IID transaction resampling conditional on the fitted models; correlations within accounts and laundering episodes may make those intervals too narrow. The paired comparisons are not adjusted for multiple testing.
- **Operational calibration.** Label-free reconstruction ranking still requires representative unlabeled validation traffic for activity normalization, and calibrated F1 requires labeled validation data. Low alert precision and the lack of controlled throughput, latency and cost measurements preclude claims of production readiness.
- **Ablation seeds.** The two ablation checkpoints use one pretraining seed each, with three
  downstream seeds. The main checkpoints use three pretraining seeds.
- **Comparability.** Published HI-Small graph-based results differ in graph construction, temporal splits and threshold selection. They are not directly comparable with our sender-side, AP-first protocol. The
  Multi-PNA reference (68.16 minority F1) is an external marker, not a target.
- **Scope.** One model size (4.29M parameters), one dataset variant, no graph features, and
  no LLM or agentic component. The project is an NLP-style tabular transformer, not a
  generative agent.

## 5.4 Future work

A priority for future work is a randomly initialized transformer control trained under the same supervised protocol, to separate the benefit of pretraining from that of the sequence architecture. Repeating the masking and time-gap ablations across independent pretraining seeds would also clarify whether the observed differences are robust. A further direction is to add the account's own laundering history as a feature and compare it with the encoder's sequence representation, using only labels available at scoring time, to separate "known account" from "known pattern".

The completed zero-shot analysis motivates several extensions. Field-specific normalization, beyond the current normalization of the aggregate reconstruction score, could address differences in the predictability of individual fields. The typology results suggest testing explicit graph or relational features for fan-in and bipartite schemes, while the account-level ranking reversal motivates evaluating alternative aggregation methods and combining supervised, reconstruction and Isolation Forest scores. Other modelling extensions include replacing bucketed amounts with continuous or FX-normalized embeddings, adding time-aware positional embeddings (FATA-Trans), and extending the window or adding hierarchical memory for busy accounts. More pretraining seeds and larger models would test whether the 4.29M-parameter checkpoint is capacity-limited. Stronger LightGBM and graph baselines should be tuned using validation data and compared under the same chronological splits and scoring protocol.

Evaluation should extend to additional chronological windows, held-out accounts and, where feasible, appropriately governed real financial data. Account- or episode-cluster bootstrap intervals would better reflect dependence among transactions. A prospective replay of a rolling alert queue should measure detection delay, duplicate alerts, analyst workload and precision at practical review budgets. Controlled hardware profiling should establish throughput and scoring cost before making deployment claims.

For deployment (Section 4), the system would run the encoder on causal account windows, export scores to an alert queue, and monitor score drift, alert volume and per-typology recall where reviewed labels are available. Human review of top alerts would feed back into labels and threshold updates. The pass-through signature should be monitored explicitly: if real traffic lacks it, the encoder's advantage may not hold.

Overall, the experiments demonstrate that a pretrained, fine-tuned sequential transaction encoder can substantially outperform the evaluated tabular comparators even with very limited labeled data. Reconstruction provides a second, label-free anomaly-ranking mechanism, but its low absolute precision and weaker performance under account aggregation limit its standalone usefulness. The central next challenge is to determine how much of the supervised advantage comes specifically from self-supervised pretraining, and whether the advantage persists beyond the simulator under realistic AML review conditions.

## 5.5 References and resources

- Altman, E., Blanuša, J., von Niederhäusern, M., Egressy, B., Anghel, A., and Atasu, K.
  "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models." NeurIPS
  2023 Datasets and Benchmarks. arXiv:2306.16424.
- Padhi, I., Schiff, Y., Melnyk, I., Rigotti, M., and de Gortari Briseno, Y. "Tabular
  Transformers for Modeling Multivariate Time Series." ICASSP 2021. arXiv:2011.01843.
- Zhang, Z., et al. "FATA-Trans: Field And Time Aware Transformer for Sequential Tabular
  Data." CIKM 2023. arXiv:2310.13818.
- Luetto, S., et al. "One Transformer for All Time Series" (UniTTab). Machine Learning, 2025.
  arXiv:2302.06375.
- Egressy, B., Blanuša, J., von Niederhäusern, M., and Wattenhofer, R. "Provably Powerful
  Graph Neural Networks for Directed Multigraphs." AAAI 2024. arXiv:2306.11586.
- Bilgi, E. and Atasu, K. "Multigraph Message Passing with Bi-Directional Multi-Edge
  Aggregations" (MEGA-GNN). arXiv:2412.00241.
- IBM TabFormer: https://github.com/IBM/TabFormer
- IBM Multi-GNN: https://github.com/IBM/Multi-GNN
- Dataset: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- Project repository: https://github.com/ted-cc6/TabBERT_AML — evaluation code in `Portion4/` and final experimental artifacts in `Portion4/outputs_final/`, including the per-run metrics, bootstrap intervals, paired comparisons and typology results.
- Tools: PyTorch, LightGBM, scikit-learn, pandas, NumPy and Matplotlib.