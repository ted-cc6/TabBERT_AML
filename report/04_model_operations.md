# 4. Model Operations

*ADSP 32018 final report, Section 4. Draft, 8 December 2026.*

This section describes how the evaluated detector would be operated, and it separates the
implemented system from the components that a production deployment would add. The
evaluated system is a transaction scorer built on the pretrained encoder. It does not
contain an LLM, a vector database, or an autonomous agent. The LLM and agent layers below
are proposed analyst-assistance components, clearly marked as such, because they are the
natural place to add explanation and case retrieval without making the risk score less
auditable.

## 4.1 Deployment architecture

The scoring path is a deterministic pipeline. Each transaction is scored from the sender's
causal history, and every artifact that shaped the score is versioned.

```
Transaction feed
  -> append-only event store (sender and receiver events)
  -> window builder (last 32 causal events, train-fitted tokenizer)
  -> encoder scoring service (versioned checkpoint)
  -> calibration and alert policy (validation-frozen threshold, top-k budget)
  -> alert queue (score, evidence, model version)
  -> analyst review -> disposition store -> retraining
```

**Ingestion.** Each transaction produces a sender event and a receiver event. Events are
appended to an event store keyed by account and timestamp. The store is the source of
truth for both scoring and audit; it is never rewritten in place. Late or corrected
transactions are appended with an effective timestamp, and the window builder ignores
events that arrive after the target's scoring time.

**Window building.** For a target transaction, the builder reads the sender's last 32
events up to and including the target, applies the train-fitted vocabularies and numeric
bins, and returns the token matrix and padding mask. The rule is causal: no event after the
target enters the window. The tokenizer version is stored with the window, so a score can
be reproduced after a vocabulary update.

**Scoring service.** The encoder and classification head (4.29M parameters) are exported to
TorchScript or ONNX and served behind an internal API. The service accepts a batch of
windows, returns a laundering probability per target, and optionally returns per-field
reconstruction scores for the cold-start path. The response includes the model version and
the tokenizer version.

**Calibration and alert policy.** The F1 threshold is chosen on a held-out validation
period and frozen before test. The alert policy ranks transactions and releases the top
`ceil(0.005N)` or `ceil(0.01N)` scores for review, where `N` is the number of scored
transactions in the period. The policy is a capacity decision, not a model decision.

**Alert queue.** Each alert carries the target transaction, the score, the model and
tokenizer versions, the strongest evidence (recent events, a matched inbound payment when
one exists, account activity, and the pattern tag when available), and a link to the full
window. Alerts are grouped by sender account and time so that one scheme does not produce
dozens of near-duplicate rows.

**Review and feedback.** Analysts mark each alert as a true positive, false positive, or
needs more information; the disposition and notes are written to a label store. Those
labels feed the maintenance loop in Section 4.5.

### 4.1.1 Operating point and review capacity

The final evaluation gives the operating trade-off at 5% supervision. On the test period,
the 1% budget is 8,628 alerts from 862,792 transactions; the encoder recovers 62.73% of
laundering at 6.95% precision. The 0.5% budget is 4,314 alerts, with 56.35% recall and
12.49% precision. At full supervision, the 1% budget recovers 77.86% at 8.63% precision
(Section 3). These are retrospective test measurements, not production volumes, but they
set the review problem: most alerts are false positives, and the tighter budget roughly
doubles precision at a modest recall cost.

A deployment should therefore start at the tighter budget, or at a budget set by analyst
capacity, and treat the score as a triage aid. The alert queue should expose the score and
the evidence together, so an analyst can dismiss a weak alert quickly. The queue should
also report the number of unreviewed alerts and the age of the oldest alert, because a
backlog changes the effective recall even when the model has not changed.

### 4.1.2 Storage and audit

The deployment needs four stores: the event store, the score store, the label and
disposition store, and the model registry. Every score row carries `transaction_id`,
`model_version`, `tokenizer_version`, `threshold_version`, `score`, and `scored_at`. The
registry holds the checkpoint hash, the encoder configuration, the vocabulary and bin file,
the threshold, the training data snapshot, and the code commit. An auditor can rebuild any
alert from these records without access to the training environment.

### 4.1.3 Latency and throughput

The encoder is small enough for CPU inference, and a batched GPU service would be faster,
but the project did not measure end-to-end latency, throughput, or cost. The first
deployment should run as a scheduled batch over a rolling window, not as a claim of
real-time scoring. A production plan should measure p50 and p95 latency, windows per second,
memory use, and the cost per million windows on named hardware before setting a service
level objective. Until those measurements exist, the architecture is a design, not a
capacity claim.

## 4.2 LLM integration

### 4.2.1 The scoring path stays deterministic

The detector is not an LLM. Transaction data is a small, structured vocabulary; the encoder
was trained for this vocabulary and produces a calibrated score. Keeping the scoring path
deterministic makes alerts reproducible, keeps latency and cost predictable, and avoids
sending account data to an external model. It also keeps the risk decision separate from
any generated explanation. An LLM can help an analyst read an alert, but it should not
produce the score that decides whether the alert exists.

### 4.2.2 Proposed analyst-assist LLM

A production version could add an LLM assistant that drafts a short case brief from the
structured alert payload. The assistant would receive the target transaction, the recent
window, the matched inbound payment if present, the account's activity summary, the model
score, and the pattern tag. It would return a brief with four parts: what the model
flagged, which evidence supports it, what the analyst should check next, and which
transaction IDs support each claim. The analyst edits or rejects the brief before it enters
the case record.

The assistant can run as a hosted API service for speed, or as a local open-weight model
when account data cannot leave the institution. In either case, the prompt template and
the model version are recorded with the brief. The assistant has no authority to change the
score, close an alert, or file a report. It is a writing and retrieval aid.

Status: proposed. The evaluated system in Section 3 contains no LLM, and no assistant was
evaluated. The design is included because the rubric asks for an LLM integration point and
because an explanation layer is the most plausible use of an LLM in this workflow.

## 4.3 Retrieval pipelines

### 4.3.1 Operational retrieval

The system already retrieves account history. The window builder is a deterministic
retrieval over the event store: for a target, it returns the sender's last 32 events and
the tokenized representation. This is the retrieval that matters for scoring, and it is
versioned with the tokenizer. The score store and disposition store are also queryable by
transaction, account, and time.

### 4.3.2 Proposed similar-case index

A useful extension is a vector index over the encoder's 512-dimensional representation
(the target vector plus the window mean). The index would store one vector per scored
transaction, with metadata for account, time, score, pattern tag, and analyst disposition.
For a new alert, the system would retrieve the nearest historical alerts and their
dispositions, then show them in the analyst view and pass them to the LLM assistant as
precedents.

The index has to be versioned with the encoder. A new checkpoint or a new tokenizer
produces a new embedding space, so the old index cannot be mixed with the new one. The
rebuild is part of the model release. Retrieval must also respect time: only cases that were
closed before the new alert's scoring time are eligible, so a later disposition cannot leak
into an earlier review. Access controls apply to the case text and to the labels.

Status: proposed. The project exported 26 GB of embeddings for five checkpoints (five sets
of 5.08M transactions by 512 values), so the raw material exists. No vector database was
built or evaluated.

## 4.4 Agent orchestration

### 4.4.1 Deterministic orchestration

The current pipeline is orchestrated by a scheduler and a work queue. The steps are fixed:
ingest, build windows, score, apply the threshold and budget, enqueue alerts, and write the
audit record. Retries are idempotent by `transaction_id` and model version. This is
deliberately simple: a failed scoring job can be replayed without duplicating alerts, and
the order of operations is visible in logs.

### 4.4.2 Proposed bounded agent

An agent could handle the evidence-gathering part of triage. Given an alert, it would plan a
short sequence: query the event store for the account's recent history, retrieve similar
closed cases, check the pattern rules, and assemble the evidence packet for the LLM brief.
Its tools would be allow-listed: read-only event queries, the similar-case index, the
pattern rules, and the scoring service. It would have a small working memory for the case
state and the analyst's notes, and it would stop when the evidence packet is complete.

The agent would not take external actions. It could not freeze an account, contact a
customer, or file a regulatory report. Every tool call and every model output would be
logged, and the analyst would approve the brief before it is used. The agent's value is
speed and consistency in assembling evidence, not autonomy in the decision.

Status: proposed. The project evaluated no agent. The deterministic pipeline is the
implemented orchestration, and the agent layer is a design for a later version.

## 4.5 Maintenance plan

### 4.5.1 Versioning and the model registry

Every artifact that can change a score is versioned: the pretrained checkpoint, the
fine-tuned head, the tokenizer and numeric bins, the feature definitions, the calibration
threshold, the alert policy, the code commit, and the training data snapshot. The registry
stores these as immutable artifacts and gives each a content hash. A score record points to
the registry entry, so a review can reconstruct the exact model and window that produced an
alert.

The proposed LLM layer adds two more versioned artifacts: the prompt template and the
retrieval index. The prompt template lives in Git with a semantic version and a changelog.
The index is rebuilt on every encoder release and carries the model version in its name.

### 4.5.2 Model updates and fine-tuning

Retraining is triggered by one of three events: a scheduled review (for example, quarterly),
a sustained change in the reviewed-alert precision or the score distribution, or a material
change in the label mix or the laundering patterns. The procedure is fixed:

1. Build a candidate on a time-based training period and a separate validation period.
2. Compare it with the champion on average precision, F1 at the validation threshold,
   precision and recall at the 0.5% and 1% budgets, per-pattern recall where labels exist,
   and the secondary account-level view.
3. Use paired bootstrap intervals on the same test transactions, and check the result on
   more than one seed.
4. Run the candidate in shadow mode, where it scores the same traffic but does not create
   alerts.
5. Promote only if the candidate is non-inferior on the pre-registered metrics and does not
   regress on a pattern group that matters to the review team. Keep the previous version
   ready for rollback.

A pretraining refresh follows the same discipline. New unlabelled history is added to the
pretraining period, the vocabularies and bins are refitted on the new training period, the
embeddings are re-exported, and the similar-case index is rebuilt. The old checkpoint and
index remain available until the new version clears shadow mode.

The 5% label result is a useful starting point, not a reason to stop collecting labels. A
production model should use all confirmed labels available at training time, and it should
retrain as the label store grows. The label-efficiency curve in Section 3 shows that more
labels improve the encoder; the operating point should move with the label supply.

### 4.5.3 Monitoring

Monitoring covers the data, the scores, the outcomes, and the system.

| Layer | Signals | Action |
| --- | --- | --- |
| Data | Schema changes, missing fields, volume, account activity, token and OOV rates | Block scoring if the window builder cannot reproduce the training distribution |
| Scores | Score distribution, calibration curve, alert volume, score by segment and pattern | Recalibrate or investigate when the distribution shifts beyond a set band |
| Outcomes | Precision on reviewed alerts, recall on confirmed cases, per-pattern recall, time to review | Retrain or adjust the budget when precision or recall falls |
| Pass-through | Share of alerts with a matched inbound amount in the prior five events | Investigate if the share falls; the encoder's advantage may depend on this simulator regularity |
| System | Latency, throughput, error rate, queue backlog, oldest unreviewed alert | Page the on-call operator when the backlog or error rate crosses a threshold |
| LLM briefs | Citation coverage, unsupported-claim rate, refusal rate, cost and latency | Disable the assistant and fall back to the template if grounding checks fail |

The pass-through signal deserves its own monitor. The diagnostic in Section 5 shows that
47% of validation positives contain an inbound payment with the target's amount bucket in
the previous five events, against 7% of negatives, and that the encoder concentrates on
those cases. If real traffic has a much lower pass-through prevalence, the model's advantage
may shrink. Tracking the share of alerts with a matched inbound event gives an early warning
that the simulator regularity is not present in production.

### 4.5.4 Prompt updates and hallucination checks

The core system has no prompts. The proposed LLM layer does, and its prompts need the same
discipline as code. Each prompt template is stored in Git with a version, an owner, and a
short description of the change. Before a prompt change is released, it runs against a
fixed set of historical alerts with known dispositions. The evaluation checks format,
citation coverage, and whether the brief states anything the evidence does not support.

Hallucination control is retrieval-grounded. The assistant must cite transaction IDs or
evidence fields for every factual claim, and it must not produce a risk score, a legal
conclusion, or a recommendation to close an account. An automated check verifies that each
cited ID exists in the case window and that the cited field supports the claim. A sample of
briefs is reviewed by an analyst each week. If the citation check fails, the assistant
falls back to a deterministic template that lists the score and the evidence without
generated prose. All prompts and responses are logged with the prompt version and the model
version, and sensitive fields are redacted in the log.

### 4.5.5 Feedback loops and human review

Analyst dispositions are the main source of new labels. Each review records a label, a
pattern tag when the analyst can assign one, and a short reason. The label store feeds the
next fine-tuning run and the threshold review. Alerts near the decision boundary, or in
pattern groups with weak recall, are sampled for active learning so that review capacity is
spent where it improves the model.

The review budget is a policy choice. At the 1% budget the model produces 8,628 alerts for
862,792 test transactions at 6.95% precision; at 0.5% it produces 4,314 at 12.49% precision.
A team with limited capacity should start at 0.5%, measure the precision and recall on the
reviewed sample, and widen the budget only if the review team can absorb the extra work.
The threshold is re-selected on new validation data at each model release; it is never
selected on test.

### 4.5.6 Incident response and rollback

A drift or performance alert starts a fixed playbook: freeze the alert policy at the last
known-good threshold, check the ingestion and window-building logs, compare the champion
and the shadow candidate on the same traffic, and decide whether to recalibrate, retrain, or
roll back. The registry keeps the previous checkpoint, tokenizer, threshold, and index, so a
rollback is a configuration change, not a rebuild. If the LLM assistant fails its grounding
check, it is disabled and the template brief is used; the scoring path is unaffected.

## 4.6 Rollout plan and risks

The rollout has four stages:

1. **Offline replay.** Score a historical period, compare with the reviewed outcomes, and
   confirm that the alert volume and precision match the evaluation.
2. **Shadow mode.** Score live traffic without creating alerts, measure latency, volume,
   and drift, and compare the shadow scores with the current process.
3. **Analyst pilot.** Release alerts at the 0.5% budget to a small review team, measure
   precision, recall, time to review, and the usefulness of the evidence packet.
4. **Production.** Release at the budget the team can absorb, with monitoring, a rollback
   plan, and a periodic review of the threshold and the pattern mix.

The risks are known and should be stated in the deployment record. The data is synthetic,
so the model has not been validated on real bank traffic. The transaction-level precision is
low, so human review is essential. The account-level analysis in Section 3 reverses the
ranking between reconstruction and Isolation Forest, so the unit of investigation must be
chosen before the queue is designed. The pass-through pattern may be a simulator artifact.
The project did not measure latency, throughput, or cost. The LLM and agent layers are
proposed and were not evaluated. Privacy, access control, and regulatory review are
prerequisites for any real deployment.

## 4.7 Implementation status and deployment scope

| Component | Implemented in the project | Proposed for deployment |
| --- | --- | --- |
| LLM integration | None. The detector is the encoder. | Analyst-assist LLM for grounded case briefs; hosted API or local model; no score authority |
| Retrieval pipelines | Event store and causal window builder; offline score and label stores | Vector index over 512-d encoder embeddings for similar-case retrieval; versioned with the model |
| Agent orchestration | Deterministic scheduler and queue; idempotent scoring | Bounded evidence-gathering agent with read-only tools, case memory, and human approval |
| Prompt updates and versioning | Not applicable to the core system | Git-versioned prompt templates, regression set, changelog |
| Model updates and fine-tuning | Offline training, validation, and evaluation; checkpoints and embeddings exported | Registry, shadow deployment, temporal validation, rollback |
| Monitoring drift and performance | Offline test evaluation, bootstrap intervals, error analysis | Data, score, outcome, pass-through, system, and LLM dashboards with alert thresholds |
| Hallucination and factuality | Not applicable without an LLM | Citation-grounded briefs, automated citation checks, weekly human audit, template fallback |
| Feedback loops and human-in-the-loop | Labels exist offline; review workflow proposed | Disposition store, active learning, threshold review, retraining loop |

The separation in this table is the main point of the section. The evaluated contribution
is the deterministic scoring pipeline and its evaluation. The LLM, retrieval, and agent
components are a design for a later version, and they should not be described as validated
parts of the current system.
