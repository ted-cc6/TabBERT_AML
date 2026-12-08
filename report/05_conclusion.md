# 5. Conclusion

*Superseded by [`05_conclusion_revised.md`](05_conclusion_revised.md) (8 December 2026). Kept for history.*

*ADSP 32018 final report, Section 5. Draft, 6 December 2026.*

## 5.1 What the experiments found

The project asked three questions. Does self-supervised pretraining improve laundering
detection when labels are scarce (RQ1)? Can the encoder's reconstruction error flag
laundering without labels (RQ2)? Do the masking scheme and the time-gap token change
downstream results (RQ3)? The short answers are: yes for the fine-tuned encoder, partly for
the frozen embeddings, not yet settled for the reconstruction score, and mixed for the
ablations.

**RQ1, label efficiency.** The fine-tuned encoder is the strongest method at every label
fraction. Table 5.1 gives the test PR AUC means over three seeds. At 1% labels, with 26
positives, it reaches 0.293 against 0.008 for LightGBM on features; at 5% it reaches 0.416
against 0.0065; at 100% it reaches 0.539 against 0.009. The frozen embeddings raise the
feature baseline at every fraction (0.0121 against 0.0081 at 1%, 0.0182 against 0.0088 at
100%) but never lift it above 0.02. The rules and Isolation Forest baselines sit near random
(0.0018 and 0.0017 test PR AUC).

**Table 5.1. Test PR AUC by method and label fraction (mean over three seeds).**

| Method | 1% | 2% | 5% | 20% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules | | | | | 0.0018 |
| Isolation Forest | | | | | 0.0017 |
| LightGBM, 21 features | 0.0081 | 0.0075 | 0.0065 | 0.0092 | 0.0088 |
| LightGBM + embeddings | 0.0121 | 0.0172 | 0.0163 | 0.0148 | 0.0182 |
| Fine-tuned encoder | 0.2931 | 0.4221 | 0.4157 | 0.4851 | 0.5388 |

H1 predicted that pretrained embeddings would help most at 1% and 5% and that the gap would
shrink or disappear at 100%. The data does not support that shape for the
embedding-plus-LightGBM comparison: the relative gain does not shrink at 100%, and it is at
least as large as at 1%. The fine-tuned encoder's lead over the feature baseline is larger
in absolute terms at 100% than at 1%, because the encoder keeps improving with labels while
the feature model stays flat. The useful reading is narrower: sequence pretraining produces
a strong classifier at every fraction, and it is the only method here that works at low
labels.

**RQ2, zero-shot anomaly detection.** The preliminary reconstruction score reaches 0.0113
validation PR AUC, about ten times the 0.11% positive rate, and beats Isolation Forest
(0.0023 validation PR AUC). That is real signal, but it is far below the fine-tuned
encoder's 0.428 validation PR AUC at 5% labels. Per field, the bank, payment format and
amount are more surprising for laundering; the time gap runs the other way. The final
Experiment B analysis will normalise per field and within account activity groups, and will
report per-typology recall. Until that analysis is complete, H2 (reconstruction catches
bursty amounts but misses cycles and scatter-gather) remains untested. The reference
fine-tune's per-typology recall is high across all eight typologies because most schemes
contain a pass-through leg, which is a different mechanism from the reconstruction score.

**RQ3, ablations.** Whole-transaction masking is slightly better than field-level masking
for the fine-tuned encoder at 5% labels (0.431 against 0.416 test PR AUC, within seed noise),
so the field-level half of H3 is not supported. Removing the time-gap token hurts the
fine-tuned encoder (0.365 against 0.416) but not the embedding-plus-LightGBM model (0.020
against 0.016), so the Δt half of H3 holds for the encoder only. The ablation checkpoints use
one pretraining seed, which limits how much weight these differences can carry.

## 5.2 Why the encoder wins

The pass-through diagnostic gives the clearest mechanism. In validation, 47% of positives
contain a received event with the target's amount bucket in the last five events, against 7%
of negatives. The encoder captures 83% of those pass-through positives in the top 1,000 rows
and 94% in the top 1%; the other 548 positives are captured at 13% and 37%. The 21
engineered features average amounts over 24 hours by currency and cannot express the ordered
match. A LightGBM with 14 hand-made sequence features reaches 0.0151 validation PR AUC at 5%
labels, still about 28 times below the encoder. The account's own laundering history is the
strongest simple signal (0.0723 validation PR AUC with all train labels, 0.0127 with 5%),
and it still trails the encoder at 5% by a wide margin.

This mechanism is also the main caveat. The pass-through pattern is a regularity of the
simulator. Real laundering may be less regular, and the encoder's advantage may shrink on
real bank data. The report should present the result as evidence about a realistic
simulation, with the simulator artifact named.

## 5.3 Limitations

- **Synthetic data.** All results describe AMLworld, not real transactions. The generator's
  schemes and the pass-through signature are not guaranteed to transfer.
- **Short time span.** The main period is ten days, with a separate eight-day tail. Test
  covers two days and 956 positives; per-typology groups have only a few dozen positives, so
  confidence intervals will be wide. The tail stays out of the headline metrics.
- **Calendar mix.** Train has one weekend, validation none, and test a Saturday. Weekend
  volume changes the laundering rate, so part of any train-to-test difference is calendar,
  not model.
- **Sender-side view.** Each transaction is scored from the sender's history only. Fan-in,
  cycle and parts of scatter-gather and bipartite are spread across accounts and are hard to
  see. A graph model sees the whole network and is expected to do better on those typologies.
- **Window memory.** The encoder sees 32 events, which for a busy account can cover minutes.
  The engineered features include seven-day counts and full account history, so the tabular
  baseline has a longer memory. Its weak result says the sequence representation matters more
  than memory length here, but the comparison is not a clean test of that point.
- **Tokenisation loss.** Amounts are bucketed in native currency; the exact amount, the
  exchange rate, and within-bucket differences are invisible. Rare high buckets collapse in
  the embedding space (Figure 2.3 in Section 2). The top bucket also absorbs all values above
  the train maximum.
- **Label and split definition.** Labels are per transaction; the account-level view is
  secondary and needs a positive definition. The split is by time, so accounts are not held
  out and the model is evaluated on known accounts and future transactions.
- **Low-label instability.** The 1% subset has 26 positives and ranges from 0.194 to 0.389
  test PR AUC across seeds. The 2% subset (51 positives) is steadier. All low-label cells
  should be read with their positive counts.
- **Ablation seeds.** The two ablation checkpoints use one pretraining seed each, with three
  downstream seeds. The main checkpoints use three pretraining seeds.
- **Comparability.** Published HI-Small results use graph features, a 60-20-20 temporal
  split, and F1 at a fixed 0.5 threshold; some build the test graph with later edges. They
  are not directly comparable with our time-based, sender-side, PR-AUC-first protocol. The
  Multi-PNA reference (68.16 minority F1) is an external marker, not a target.
- **Scope.** One model size (4.29M parameters), one dataset variant, no graph features, and
  no LLM or agentic component. The project is an NLP-style tabular transformer, not a
  generative agent.

## 5.4 Future work

The next step is the final zero-shot analysis: normalise each reconstruction field, group
accounts by activity, and report per-typology recall next to Isolation Forest. A second
direction is to add the account's own laundering history as a feature and compare it with
the encoder's sequence representation, which would separate "known account" from "known
pattern".

On the modelling side, four extensions are plausible: add graph or relational features to
see fan-in and cycle schemes; replace bucketed amounts with a continuous or FX-normalised
amount embedding; add a time-aware position embedding (FATA-Trans) alongside the time-gap
token; and extend the window or add a hierarchical memory for busy accounts. More
pretraining seeds and a larger model would test whether the 4.29M checkpoint is
capacity-limited. A validation-only random search over LightGBM could replace the 2x2 check,
but with 127 positives at 5% labels the gain is likely to be noise.

For deployment (Section 4), the system would run the encoder offline on account windows,
export scores to the alert queue, and monitor score drift, alert volume, and per-typology
recall. Human review of top alerts would feed back into labels and threshold updates. The
pass-through signature should be monitored explicitly: if real traffic lacks it, the
encoder's advantage may not hold.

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
- Tools: PyTorch 2.11, LightGBM 4.7, scikit-learn 1.9, pandas 3.1, NumPy 2.5.
