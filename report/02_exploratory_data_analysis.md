# 2. Exploratory Data Analysis

*ADSP 32018 final report, Section 2. Draft, 6 December 2026.*

## 2.1 Data source and scope

The data is the HI-Small variant of the IBM Transactions for Anti-Money Laundering (AML)
dataset (Altman et al., NeurIPS 2023), produced by the AMLworld simulator. It is
synthetic: the transactions imitate interbank payments, but the laundering labels and
patterns come from the generator, not from a bank. We use it because it is public, large,
and carries transaction-level labels with eight named laundering typologies.

The file contains 5,078,345 transactions across 515,088 accounts, dated 2022-09-01 to
2022-09-18, with 5,177 laundering transactions (0.1019%). The source timestamps are
minute-precision and carry no time zone. Table 2.1 lists the split sizes used throughout
the report.

**Table 2.1. Transactions and laundering labels by split.**

| Split | Period | Transactions | Laundering | Rate |
| --- | --- | ---: | ---: | ---: |
| Train | 1-6 Sep | 3,248,921 | 2,530 | 0.0779% |
| Validation | 7-8 Sep | 965,524 | 1,036 | 0.1073% |
| Test | 9-10 Sep | 862,792 | 956 | 0.1108% |
| Tail | 11-18 Sep | 1,108 | 655 | 59.1155% |

The split is by time, not by random rows. The main period is cut 60/20/20 by elapsed time.
The 11-18 September rows are kept as a separate tail because normal traffic stops after
10 September; a literal 60/20/20 over the full range would leave validation and test with a
few hundred rows, mostly laundering. Section 3 fits on train, chooses every setting on
validation, and reads test once. The tail never enters the headline metrics.

## 2.2 Schema and missing values

The source CSV has eleven columns: Timestamp, From Bank, From Account, To Bank, To Account,
Amount Received, Receiving Currency, Amount Paid, Payment Currency, Payment Format, and
Is Laundering. The two account columns identify the sender and the receiver. Bank
identifiers are combined with account numbers as `bank:account`; a transaction produces one
sender event and one receiver event, so 5,078,345 transactions become 10,156,690 account
events.

There are no missing values in any source column. Every account key is populated, every
amount is positive, and every transaction has a label. The processed feature file contains
no infinities. Categorical vocabularies, amount bins and time-gap bins are fitted on the
training period only. Table 2.2 summarizes the processed outputs used here and in Section 3.

**Table 2.2. Processed files used in the analysis.**

| File | Rows | Content |
| --- | ---: | --- |
| `transactions_clean.csv.gz` | 5,078,345 | One row per transaction with normalized accounts, split, label and typology |
| `event_tokens.npz` | 10,156,690 x 6 | Six field tokens per account event |
| `window_index.csv.gz` | 5,078,345 | Target event and causal window start per transaction |
| `engineered_features.csv.gz` | 5,078,345 | 21 history features for the tabular baselines |
| `label_subsets.csv.gz` | 2,729,103 | Membership rows for the 1%, 2%, 5% and 20% train subsets, seeds 42-44 |
| `label_subset_100pct.csv.gz` | 3,248,921 | Full train list, shared by all seeds |

## 2.3 Label and typology distribution

The positive rate is low in every main split (0.08% to 0.11%) and very high in the tail
(59%). Table 2.1 gives the counts. The patterns file names eight laundering typologies;
3,209 transactions match a pattern row, and the remaining 1,968 positives are untagged.
"Untagged" means the patterns file does not cover the transaction; it is not a negative
label. Table 2.3 and Figure 2.1 give the distribution.

**Table 2.3. Laundering transactions by typology.**

| Typology | Transactions | Share of positives |
| --- | ---: | ---: |
| Untagged | 1,968 | 38.0% |
| Gather-scatter | 716 | 13.8% |
| Scatter-gather | 626 | 12.1% |
| Stack | 466 | 9.0% |
| Fan-out | 342 | 6.6% |
| Fan-in | 318 | 6.1% |
| Cycle | 287 | 5.5% |
| Bipartite | 263 | 5.1% |
| Random | 191 | 3.7% |

![Laundering transactions by typology](figures/typology_counts.svg)

**Figure 2.1. Laundering transactions by typology.**

Gather-scatter (716) and scatter-gather (626) are the most common named patterns; cycle
(287), bipartite (263) and random (191) are the rarest. The low counts matter for
evaluation: the test split has 956 positives in total, so a per-typology recall estimate for
cycle or random rests on a few dozen rows. Sentiment and topic distributions do not apply to
transaction fields; the label and typology distributions in Table 2.3 are the corresponding
views.

## 2.4 From transactions to token sequences

The model reads account histories, not single rows. Each transaction is predicted from the
sender's history: the window ends at the sender event, contains at most 32 events, and never
includes a later event. Same-minute ties are ordered by transaction_id, with sent before
received. The sender's twin received event for a self-transfer is kept out of its own target
window.

Each event has six field tokens (Table 2.4). Payment format, currency, counterparty bank and
direction are categorical; amount and time gap are bucketed.

**Table 2.4. Token fields and vocabulary sizes, including special IDs.**

| Field | Vocabulary | Meaning |
| --- | ---: | --- |
| Payment format | 10 | Cheque, credit card, ACH, cash, reinvestment, wire, Bitcoin |
| Currency | 18 | 15 currencies plus special IDs |
| Counterparty bank | 30,531 | Bank ID of the other side of the event |
| Direction | 5 | Sent or received |
| Amount bucket | 68 | 64 log-scale buckets, about 1.54x per step |
| Time gap bucket | 36 | 32 log-scale buckets from 0 minutes to the train maximum |

The vocabulary sizes include PAD=0, UNK=1, MASK=2 and, for the time gap, NO_HISTORY=3. The
real vocabulary is fitted on train events only, so no validation or test token shapes the
embedding tables.

Account sequences are short. Across all accounts the event-count quantiles are 6 at the
median, 51 at the 90th percentile, 70 at the 95th, 119 at the 99th, and 169,756 at the
maximum. In the training period the 90th percentile is 32, which fixed the window at 32.
After padding, the mean window length is 21.0 events, the median is 27, 45.5% of windows
are full, and 8.5% contain a single event (the account's first). Figure 2.2 shows the
distribution and the chosen length.

![Account-event sequence lengths and recommended window](figures/account_sequence_lengths.svg)

**Figure 2.2. Account-event sequence lengths and the 32-event window.**

## 2.5 Token and vocabulary statistics

Table 2.5 lists the most frequent real tokens in the event matrix. Counts are per event, so
each transaction contributes two events. Payment format is identical on both legs. Currency
can differ when a conversion occurs, which is why the currency counts are not exactly twice
the transaction counts.

**Table 2.5. Most frequent token values per field (10,156,690 events).**

| Field | Values (count, share of events) |
| --- | --- |
| Payment format | Cheque 3,728,662 (36.7%), credit card 2,646,648 (26.1%), ACH 1,201,594 (11.8%), cash 981,782 (9.7%), reinvestment 962,112 (9.5%), wire 343,710 (3.4%), Bitcoin 292,182 (2.9%) |
| Currency | US dollar 3,774,513 (37.2%), euro 2,340,314 (23.0%), Swiss franc 472,744 (4.7%), yuan 420,303 (4.1%), shekel 387,172 (3.8%), rupee 382,267 (3.8%), UK pound 361,993 (3.6%), ruble 312,539 (3.1%) |
| Counterparty bank | 30,528 real bank IDs; bank 070 has 452,751 events (4.5%), bank 012 105,909 (1.0%), bank 010 94,717 (0.9%) |
| Direction | Sent 5,078,345 (50.0%), received 5,078,345 (50.0%) |
| Amount bucket | 63 of 64 buckets used; bucket 21 has 578,827 events (5.7%), bucket 20 570,426 (5.6%), bucket 22 564,083 (5.6%) |
| Time gap bucket | 31 of 32 buckets used; bucket 4 (0 minutes) has 1,208,812 events (11.9%); NO_HISTORY 515,088 (5.1%) |

The frequency profile is long-tailed for banks and concentrated for payment formats. One
bank (070) accounts for 4.5% of events, while the next four banks together account for under
4%. The amount distribution peaks in the middle buckets (16-23); the highest buckets are
rare. The time-gap distribution has a large spike at zero minutes, from sent and received
legs of self-transfers recorded in the same minute: about 1.2 million events.

There is no natural POS tag or named-entity layer in transaction data. The closest analogs
are field categories, bank entities, and token n-grams. The bank field supplies the entity
vocabulary. The pass-through bigram is the n-gram that matters for this task: a validation
diagnostic finds that 47% of laundering positives (488 of 1,036) contain an earlier received
event with the target's amount bucket in the previous five events, against 7% of negatives.
An exact 24-hour version fires on 46.2% of positives and 9.9% of negatives. Section 3 uses
this pattern to explain the encoder's scores.

Word clouds are not useful here: the bank vocabulary has 30,528 values and a word cloud would
be dominated by a few hub banks. Table 2.5 and the sequence and embedding figures carry the
same information in a readable form.

The amount-bucket embeddings after pretraining are shown in Figure 2.3. The cosine-similarity
matrix has a bright diagonal and a band of positive similarity around it, so neighbouring
log-scale buckets are closer than distant ones; the ordering was learned from context. The
block at buckets 45-63 shows the rarest high-amount buckets collapsing together, which
matches their low counts.

![Amount bucket embedding cosine similarity](figures/amount_embedding_cosine.png)

**Figure 2.3. Cosine similarity between the 64 amount-bucket embeddings after pretraining.**

## 2.6 Temporal patterns

Daily transaction volume varies by a factor of five across the main period: 1.11 million on
1 September, 0.75 million on 2 September, about 0.21 million on the 3-4 September weekend,
about 0.48 million on the weekdays, 0.65 million on 9 September, and 0.21 million on
10 September. Laundering counts stay between 322 and 539 per day, so the laundering rate
moves with normal volume: it is lowest on the busiest days and highest on the weekend and on
10 September. The tail after 10 September contains 1,108 transactions, 655 of them
laundering. Figures 2.4 to 2.6 show the daily volume, laundering count and rate.

![Daily transaction counts](figures/daily_transactions.svg)

**Figure 2.4. Daily transaction counts, 1-18 September 2022.**

![Daily laundering transaction counts](figures/daily_laundering.svg)

**Figure 2.5. Daily laundering transaction counts.**

![Daily laundering rate](figures/daily_laundering_rate.svg)

**Figure 2.6. Daily laundering rate.**

The split inherits this calendar mix: train contains one weekend (3-4 September),
validation contains none, and test contains a Saturday (10 September). Part of any
train-to-test difference can come from the calendar, not the model, so Section 3 reports
test metrics next to the split dates and positive counts.

## 2.7 Amounts, currencies and payment formats

The paid amount is heavy-tailed. The minimum is 1e-6, the mean is 4.51 million, and the
maximum is 1.046e12. On a deterministic 1-in-50 sample the median is 1,407, the 95th
percentile 611,701, and the 99th 12.78 million. The model does not see the raw number. It
sees one of 64 log-scale buckets, each about 1.54 times wider than the last, with bucket
edges fixed on the training period. Values above the train maximum fall into the top bucket,
which is a deliberate leakage guard.

The 15 currencies are dominated by the US dollar (1,895,172 transactions) and the euro
(1,168,297). Table 2.6 lists the payment formats. Amounts are bucketed in their native
currency with no conversion, so the same bucket means different real values across
currencies. The currency token is always present, but the model has to learn the relation. A
second USD-normalized amount field is a natural extension.

**Table 2.6. Transactions by payment format.**

| Payment format | Transactions |
| --- | ---: |
| Cheque | 1,864,331 |
| Credit card | 1,323,324 |
| ACH | 600,797 |
| Cash | 490,891 |
| Reinvestment | 481,056 |
| Wire | 171,855 |
| Bitcoin | 146,091 |

## 2.8 Laundering typologies and the sender-side view

The sender-side window changes which typologies are visible. Fan-out is visible to the
sender: one account sends to many. Fan-in and cycle are spread across accounts, so each
sender sees one ordinary-looking leg. Scatter-gather, gather-scatter and bipartite are
partly visible to the middle accounts. This is the main reason a per-account sequence model
is expected to trail a graph model on some typologies, and it shapes the per-typology
analysis in Section 3. Table 2.3 and Figure 2.1 give the counts.

## 2.9 Sequence-level patterns and edge cases

The pass-through pattern is the clearest sequence signal. In validation, 47% of positives
contain a received event with the target's amount bucket in the last five events, against 7%
of negatives. The pattern also explains why the 21 engineered features are weak: they
average amounts over 24 hours by currency and do not ask whether an incoming amount matches
the outgoing one in order. Section 3 uses this diagnostic to interpret the encoder's scores.

Several data properties need care in modelling. Self-transfers appear twice in the same
account's history, sent and received in the same minute; about 1.2 million events have a
zero-minute gap. The account's own twin row is adjacent to the target, so masked
reconstruction accuracy for the time gap is higher than it would be without those rows. Row
order is not a useable feature: transaction_id tracks time almost exactly (Spearman 0.999),
and the simulator writes the legs of one scheme next to each other (28.6% of neighbours of a
laundering row are laundering, against 0.13% otherwise). Any feature built from row position
or adjacency would leak. The pipeline never uses transaction_id as an input.

Window length is also a weak signal. Laundering targets have a median sender history of 21
events and only 1.6% have a window of length 1, against 8.5% of all targets. The amount of
left padding is therefore informative, but it reflects account age, which is a legitimate
signal.

The data is synthetic. The simulator writes regular schemes, and the pass-through signature
may be more consistent than in real bank traffic. The synthetic-data checks that matter are
the generator's typology mix, the regular pass-through signature, and the absence of
real-world messiness such as failed transfers, reversals and late settlement. These are the
closest analog to generated-sample bias and hallucination in this dataset. The tail after
10 September is a separate stress set and stays out of the headline metrics. Accounts are
not held out: the split is by time, so the same account can appear in train and test. The
report describes known accounts and future transactions; it does not evaluate unseen
accounts.

## 2.10 What the EDA implies for the model

The EDA sets four modelling choices. The window is 32 events, the training-period 90th
percentile. Vocabularies and numeric bins come from train only. The prediction target is the
sender event, with the receiver event kept as history. The headline metrics are PR AUC and
precision and recall at a fixed alert budget, because the positive rate is 0.1% and ROC AUC
would look near perfect while saying little. The 1% label subset has 26 positives and is
unstable; 2% (51 positives) is the steadier low-label cell, and both are reported.
