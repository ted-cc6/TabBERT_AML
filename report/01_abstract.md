# 1. Abstract

*ADSP 32018 final report, Section 1. Draft, 6 December 2026.*

Anti-money-laundering (AML) teams face a label problem: confirmed laundering is rare, and
the behaviour they need to catch changes over time. This project tests whether a BERT-style
encoder pretrained on unlabelled transaction sequences improves laundering detection when
only a small share of labels is available.

We treat each transaction as a sequence of field tokens: payment format, currency,
counterparty bank, direction, a log-scale amount bucket, and the time since the account's
previous event. Each account's transaction history becomes a sentence. A two-level TabBERT
encoder with 4.29 million parameters is pretrained with masked field modelling on the
training period only. We use it in two ways: frozen embeddings added to a LightGBM
classifier, and a small classification head fine-tuned end to end.

We compare those methods with a rules baseline, Isolation Forest, and LightGBM on 21
engineered features. The comparison uses 1%, 2%, 5%, 20% and 100% of the training labels,
three seeds, a time-based split, and test metrics that are never used for a choice. A
separate zero-shot experiment scores transactions by the encoder's masked reconstruction
error and compares it with Isolation Forest.

The fine-tuned encoder is the strongest method at every label fraction. At 5% labels it
reaches 0.416 test PR AUC and 0.499 minority-class F1; LightGBM on engineered features
reaches 0.0065 PR AUC, and LightGBM plus frozen embeddings reaches 0.0163. At 100% labels
the fine-tuned encoder reaches 0.539 PR AUC. A label-free reconstruction score reaches
0.00475 test AP and 7.46% recall at the 1% alert budget, about ten times the recall of
Isolation Forest, though its precision is under 1% and it falls behind Isolation Forest at
the account level.

Much of the encoder's advantage sits in an order-aware pass-through pattern: 47% of
validation positives contain an earlier received event with the target's amount bucket in
the previous five events, against 7% of negatives. Whole-transaction masking is slightly
better than field-level masking, and removing the time-gap token hurts. The results support
sequence pretraining when labels are scarce, with the caveat that this pass-through
signature is a property of the simulator and may be weaker in real bank data.
