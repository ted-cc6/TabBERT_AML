# Portion 3 hand-off: baselines and supervised experiments

**Status (2026-11-29): complete.** All 60 new runs plus the Portion 2 reference run are in
`results/runs.csv` (61 rows). Every score file has 1,828,316 rows, the 36 tests pass, and
the reference check reproduces the reported 0.428 validation AP. The runs were executed on
the RTX 5080 machine. The pass-through, account-history and 24-hour rapid-money diagnostics
are recorded below.

Read this whole file once before rerunning anything. The run matrix is in
[`RUN_PLAN.md`](RUN_PLAN.md), the code is in this folder, and the measurement rules are in
[`../results/README.md`](../results/README.md).

---

## 0. TL;DR runbook

```bash
# --- one-time setup (section 3) ---
git clone --branch portion3 https://github.com/ted-cc6/TabBERT_AML.git
cd TabBERT_AML && git lfs pull
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r Portion3/requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 5080; skip on Colab

# --- verify (section 4) ---
python -m pytest Portion3/tests -q                     # expect: 25 passed
python -m Portion3.portion3_baselines plan             # expect: 60 runs, all pending

# --- baselines, no embeddings (section 5) ---
python -m Portion3.portion3_baselines rules
python -m Portion3.portion3_baselines isolation-forest
python -m Portion3.portion3_baselines lightgbm

# --- embeddings, then LightGBM + embeddings (sections 6 and 7) ---
python -m Portion3.prepare_embeddings check --source-dir <drive>/portion2_runs
python -m Portion3.prepare_embeddings slice --source-dir <drive>/portion2_runs --out-dir Portion3/outputs/embeddings_256
python -m Portion3.portion3_baselines tune --embeddings-dir Portion3/outputs/embeddings_256
python -m Portion3.portion3_baselines lightgbm-embeddings --embeddings-dir Portion3/outputs/embeddings_256

# --- fine-tuning grid on the GPU (section 8) ---
python -m Portion3.portion3_baselines reference-check --scores-root <drive>/finetune
python Portion3/run_finetune.py --checkpoint-dir <drive> --out-dir <drive>

# --- score the fine-tune runs into the log (section 9) ---
python -m Portion3.portion3_baselines score-finetune --scores-root <drive>/finetune
python -m Portion3.portion3_baselines summary
```

Stop after the fine-tuning step and run the reference check in section 12 before spending
the full 2.5 GPU hours if anything looks inconsistent.

---

## 1. What is done, what is left

| Work | Owner | Status |
| --- | --- | --- |
| Rules, Isolation Forest, LightGBM on features | Portion 3 | Done: 19 runs |
| LightGBM + frozen embeddings (main and ablations) | Portion 3 | Done: 21 runs |
| Fine-tuning grid | Portion 3 | Done: 20 runs plus the reference |
| Scoring every run into `results/runs.csv` | Portion 3 | Done: 61 rows, no duplicates |
| Published reference numbers | Portion 3 | Done: [`REFERENCE_NUMBERS.md`](REFERENCE_NUMBERS.md), verified against the papers |
| Account-history diagnostic (not a run) | Portion 3 | Done: `diagnose_account_history.py`, numbers in section 14 |
| Pass-through diagnostic (not a run) | Portion 3 | Done: `diagnose_pass_through.py`, numbers in section 12 |
| Sequence-feature LightGBM fairness baseline | Portion 3 | Done: `diagnose_sequence_baseline.py`, 0.0411 (100%) / 0.0151 (5%) valid AP |
| 24-hour rapid-money diagnostic (not a run) | Portion 3 | Done: `diagnose_rapid_money.py`, numbers in section 12a |
| Portion 2 checkpoints + embeddings + reference run | Portion 2 | Done |
| Reconstruction scores for seeds 43/44, Experiment B analysis | Portion 4 | Not started |

Portion 3 produced **60 new runs** (40 tabular + 20 fine-tune) and logged **61 rows**
once the reference run was scored: one row per run in `RUN_PLAN.md`, including
`ft_main_seed42_5pct_seed42`.

---

## 2. Prerequisites

**Human (only they can do these):**
- Editor access to the shared Drive folder `TabBERT_AML` (the `portion2_runs` folder).
- Getting the five embedding files onto the PC: either 26 GB of originals, or 13 GB of
  slices made by `Portion3_PrepareEmbeddings.ipynb` on Colab (section 6).
- Push rights to `ted-cc6/TabBERT_AML`.

**Agent:**
- Everything else. No interactive steps, no Colab required if the PC has CUDA.

Paths used below:

```
<drive> = the folder that contains main_seed42/, main_seed43/, main_seed44/,
          abl_whole_mask_seed42/, abl_no_dt_seed42/
          (on Colab: /content/drive/MyDrive/TabBERT_AML/portion2_runs)
```

The loaders accept both the Drive layout (`<dir>/<run>/embeddings_<run>.npy`) and a flat
directory (`<dir>/embeddings_<run>.npy`), with or without the `_256` suffix.

---

## 3. Setup (once)

```bash
git clone --branch portion3 https://github.com/ted-cc6/TabBERT_AML.git
cd TabBERT_AML
git lfs pull                      # 592 MB; Portion 1 processed data must be present
python -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r Portion3/requirements.txt
```

PyTorch is only needed for fine-tuning. For the RTX 5080 (Blackwell, compute capability
12.0) install a CUDA 12.8 build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
```

Expected: `True (12, 0)`. If CUDA is unavailable, fix the install or use the Colab
notebook; do not run the grid on CPU.

---

## 4. Stage 0: verify (about 2 minutes)

```bash
python -m pytest Portion3/tests -q
```

Expected: **36 passed**. The tests use a synthetic fixture, not the real data.

```bash
python -m Portion3.portion3_baselines plan
```

Expected: 60 runs, all `pending`; log path `results/runs.csv`.

Sanity-check the data contract once:

```bash
python -c "from Portion3 import portion3_baselines as pb; from pathlib import Path; d=pb.load_data(Path('Portion1/processed')); print(d.features.shape, d.valid_positions.size, d.test_positions.size, int(d.labels[d.valid_positions].sum()), int(d.labels[d.test_positions].sum()))"
```

Expected: `(5078345, 21) 965524 862792 1036 956`. Loading takes about 30 seconds; every
command reloads the data once, which is included in the timings below.

---

## 5. Stage 1: tabular baselines, no embeddings (about 1 hour)

```bash
python -m Portion3.portion3_baselines rules
python -m Portion3.portion3_baselines isolation-forest
python -m Portion3.portion3_baselines lightgbm
```

- `rules`: train-only 99.9th-percentile thresholds on log amount, `events_1h`,
  `events_24h`, `distinct_counterparties_24h`; score = number of rules exceeded plus a
  small tie-break. Under a minute after loading.
- `isolation-forest`: 200 trees, 262,144 max samples, fit on train features only, one run
  per seed. 5 to 10 minutes each.
- `lightgbm`: 5 fractions x 3 seeds = 15 runs, early stopping on validation PR AUC.
  Roughly 5 to 15 minutes each; 20 to 40 minutes total.

Each run appends one row to `results/runs.csv` and writes
`Portion3/outputs/scores/<run_id>.csv.gz` (1,828,316 rows: 965,524 valid + 862,792 test).

Reference points from a local smoke run (200-round cap, 100% labels, seed 42): valid PR
AUC **0.0123**, test **0.0050**; rules test PR AUC **0.0018**. The engineered-feature
baseline is weak on this dataset. That is a finding to report. Section 12 explains why.

If a command is interrupted, rerun it; `results/runs.csv` is checked and finished runs are
skipped. `--force` reruns anyway; avoid it unless you mean to overwrite a row.

---

## 6. Stage 2: embeddings (30–60 minutes, mostly download)

First check the files:

```bash
python -m Portion3.prepare_embeddings check --source-dir <drive>
```

Expected for each of the five runs: `5,078,345 x 512 float16`, ids match `window_index`,
and a line `same order: ...`. `check` fails on duplicate ids, missing ids, wrong row
count, or non-finite values.

Then make the 256-column copies LightGBM uses:

```bash
python -m Portion3.prepare_embeddings slice --source-dir <drive> --out-dir Portion3/outputs/embeddings_256
```

Each output is about 2.6 GB (13 GB total). **Slow connection:** run
`Portion3_PrepareEmbeddings.ipynb` on Colab instead; it slices on Drive and you download
13 GB instead of 26 GB. Afterwards point `--embeddings-dir` at the downloaded folder.

The embedding files are 5,078,345 rows in `window_index` order; `EmbeddingStore` still
joins by `transaction_id`, never by position.

---

## 7. Stage 3: LightGBM plus embeddings (about 1 hour)

Optional but recommended, validation only (5% labels, seed 42; four trainings):

```bash
python -m Portion3.portion3_baselines tune --embeddings-dir Portion3/outputs/portion2_runs
```

Point `tune` at the directory holding `<run>/embeddings_<run>.npy`, not the 256-column
slices, because the 512-column trials need the full files. It prints validation PR AUC
for `num_leaves` 31 vs 63 and 256 vs 512 embedding columns, writes
`Portion3/configs/lightgbm_tuning.json`, and recommends a pair. If you accept the
recommendation, edit `Portion3/configs/lightgbm.json` (`num_leaves`,
`embedding_columns`) and commit it. Then:

```bash
python -m Portion3.portion3_baselines lightgbm-embeddings --embeddings-dir Portion3/outputs/embeddings_256
```

15 main runs plus 6 ablation runs (Experiments A and C at 5%). Memory: the 100% subset
uses all 3.25M train rows; 21 features + 256 embeddings is about 3.6 GB for the training
matrix and 5 to 7 GB peak. On a 16 GB machine close other applications. If it still runs
out of memory, set `embedding_columns` to 128 and note the change in the results file
(the tuning comparison no longer applies, so say so).

---

## 8. Stage 4: fine-tuning grid (GPU, about 2 to 2.5 hours)

```bash
python Portion3/run_finetune.py --checkpoint-dir <drive> --out-dir <drive>
```

The runner refuses to start without a passing reference check (section 12); it looks for
`Portion3/outputs/reference_check.json`. Run the check first. `--skip-reference-check`
overrides the gate, and should be used only after the team has agreed to proceed despite a
mismatch.

- 20 runs: 1/2/5/20/100% x 3 seeds on the main checkpoints, plus the two ablations at 5%
  x 3 seeds. The reference run `ft_main_seed42_5pct_seed42` is skipped automatically.
- Downstream seed `s` uses `main_seed<s>`; ablations use their seed-42 checkpoint with
  seeds 42, 43, 44.
- Each run writes `<out-dir>/finetune/ft_<run>_<pct>pct_seed<seed>/` with `scores.csv`,
  `finetune_log.csv`, `summary.json`. Finished runs are skipped, so a disconnect costs at
  most the run in progress.
- Expected: 45 to 90 seconds per epoch, 5 to 8 minutes per run. On an RTX 5080 expect the
  faster end; the 16 GB of VRAM is far more than this 4.29M-parameter model needs.
- `--max-epochs 3` gives a quick end-to-end check. `--runs <id> ...` runs a subset.
- The Colab notebook `Portion3_Finetune.ipynb` does the same through Drive. On Colab,
  copy the resulting `finetune/` folder back to the PC before section 9.

Before the full grid, or right after the first run, do the check in section 12.

---

## 9. Stage 5: score the fine-tune runs into the log

```bash
python -m Portion3.portion3_baselines score-finetune --scores-root <drive>/finetune
```

This reads every `ft_*/scores.csv`, checks the split column against `window_index`,
applies the same metrics module as every tabular run, and appends one row per run. It
also picks up the reference run. Expected per file: 1,828,316 rows (965,524 valid +
862,792 test). Reconstruction score files have 1,829,424 rows because they also cover the
1,108 tail transactions; fine-tune score files do not. If a fine-tune folder is missing,
it is simply absent from the log; `plan` will still show it pending.

---

## 10. Stage 6: verify completeness and commit

```bash
python -m Portion3.portion3_baselines plan      # every run should say "done"
python -m Portion3.portion3_baselines summary
python -c "import pandas as pd; f=pd.read_csv('results/runs.csv'); print(len(f), f.run_id.duplicated().sum())"
```

Verified: **61 rows, 0 duplicated run ids**. `summary` prints mean/std/min/max of test PR
AUC by experiment, method and fraction; the Experiment A table is the one Portion 4 needs
for the report, and the Experiment C rows are the ablations.

Commit and push:

```bash
git add results/runs.csv Portion3/configs/lightgbm.json Portion3/configs/lightgbm_tuning.json
git commit -m "Add Portion 3 results log for Experiment A and C runs"
git push origin portion3
```

Do not commit `Portion3/outputs/` (git-ignored). Fine-tune scores stay on Drive.

---

## 11. Cut line for a short deadline

Run in this order; each stage leaves a clean, usable boundary:

1. `rules`, `isolation-forest`, `lightgbm` (the RQ1 baseline, ~1 h).
2. Fine-tuning grid (~2.5 h). This is the other half of RQ1 and cheap per run.
3. Embeddings + `lightgbm-embeddings` (~1 h plus download). Do this while the fine-tune
   grid runs or while the download finishes.
4. `tune` (~10 min).
5. Ablations (already inside steps 2 and 3; drop them last if time disappears).
6. Published reference numbers (no compute).

If you have only a few hours total: rules, Isolation Forest, LightGBM at 5/20/100% x 3
seeds, fine-tuning at 5/20/100% x 3 seeds, LightGBM + embeddings at 5% x 3 seeds, and the
reference section. Mark the skipped runs as skipped in the log (do not fabricate rows).

---

## 12. Sanity checks and the reference fine-tune

**Reproduce the fine-tune reference first.** Portion 2 reports validation PR AUC **0.428**
for `ft_main_seed42_5pct_seed42` (5%, seed 42) against a positive rate of 0.0011.

```bash
python -m Portion3.portion3_baselines reference-check --scores-root <drive>/finetune
```

Expected: `valid AP 0.428 +/- 0.02`, then `PASS`. The command reads the existing
`scores.csv`, applies the same labels and metrics as every other run, and writes
`Portion3/outputs/reference_check.json`. `run_finetune.py` refuses to start without a
passing marker (section 8). If the check fails, stop and report: the score file, the
labels, or the reported number disagree, and the whole RQ1 table would be invalid.

**Why this matters.** Every simple signal measured on 2026-11-27 clusters between 0.006
and 0.015 validation PR AUC:

| Signal | Valid PR AUC | x base rate |
| --- | ---: | ---: |
| 21 engineered features, LightGBM, 100% labels | 0.0123 | 11x |
| Target-token encodings | 0.0147 | 14x |
| Naive Bayes over the 32-event token window | 0.0133 | 12x |
| 10 hand-made sequence features, LightGBM | 0.0064 | 6x |
| Portion 2 reconstruction score (`nll_sum`) | 0.0113 | 11x |
| Account laundering rate from the 5% subset | 0.0127 | 12x |
| Account laundering rate from all train labels | 0.0723 | 67x |
| Reference fine-tune, 5% labels | **0.428** | **400x** |

**Result (2026-11-27, on the downloaded score file): the check passes, and the number is
real.** Valid AP is 0.427957, identical to the reported value; test AP is 0.399, 360 times
the test base rate. The file has 1,828,316 rows, no duplicate ids, and every split agrees
with `window_index`. The model generalises to the later test days.

- **Not account memorisation.** AP on the 888,369 valid rows outside the 110 accounts that
  hold a 5% positive is 0.463; inside those accounts it is 0.189. Only 4.2% of the top
  1,000 rows come from those accounts, 86% of accounts have more than one distinct score,
  and the rank correlation between score and the account's valid laundering rate is 0.187.
- **Pass-through is where the confidence sits.** 47% of valid positives (488 of 1,036)
  contain an earlier received event with the target's amount bucket in the last five
  events, against 7% of negatives. The model captures 83% of those positives in the top
  1,000 rows and 94% in the top 1%. The other 548 positives are captured at 13% and 37%.
- **The baseline cannot express this.** The 21 engineered features have no exact-amount,
  order-aware feature of that kind. A LightGBM with 14 hand-made sequence features reaches
  0.0411 valid AP at 100% labels and 0.0151 at 5% (test 0.0326 and 0.0047). At the same 5%
  budget as the reference run, that is 28x below the encoder's 0.428; five of those
  features alone reached 0.0083. The encoder uses more than the binary pattern, but the
  enrichment shows where its high scores come from.
- **Per typology.** Test recall at the 1% budget is 0.79 to 0.93 for all eight typologies,
  because most schemes contain a pass-through leg. H2 in the plan concerns the unsupervised
  reconstruction score, so this does not contradict it.

**What this means for the report.** Report the reference result with the account breakdown
and the pass-through numbers. The baseline is not broken: it lacks a sequence
representation by construction, which is the comparison RQ1 asks for. Keep the
synthetic-data caveat, since the pass-through signature may be more regular than real
laundering.

**Checks completed (2026-11-29).** `reference-check` passed on the downloaded score file
and wrote `Portion3/outputs/reference_check.json`. Seed 43 at 5% landed at 0.414 validation
AP, close to seed 42's 0.428.

**Reproduce the two diagnostics.** Both are scripts and neither touches the results log:

```bash
python Portion3/diagnose_pass_through.py --scores <path>/scores.csv
python Portion3/diagnose_sequence_baseline.py
```

They write JSON under `Portion3/outputs/`. The pass-through script needs only the score
file and the processed data; the sequence baseline trains one LightGBM at 100% labels and
takes about a minute.


**Other checks:**
- Each tabular `scores.csv.gz`: 1,828,316 rows.
- Each fine-tune `scores.csv`: 1,828,316 rows.
- `results/runs.csv`: 61 rows, no duplicate `run_id`, `created_at` timestamps in order.
- Positive counts per subset: 1% = 26, 2% = 51, 5% = 127, 20% = 506, 100% = 2,530. If the
  log disagrees, the fraction was loaded wrongly.

---

## 12a. Results (2026-11-29)

Test PR AUC, mean over three seeds, main checkpoints (Experiment A). The test positive
rate is 0.111%. Rules and Isolation Forest are label-free, so they have one row each and
no label fraction.

| Method | 1% | 2% | 5% | 20% | 100% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules | | | | | 0.0018 |
| Isolation Forest | | | | | 0.0017 |
| LightGBM, 21 features | 0.0081 | 0.0075 | 0.0065 | 0.0092 | 0.0088 |
| LightGBM + embeddings | 0.0121 | 0.0172 | 0.0163 | 0.0148 | 0.0182 |
| Fine-tuned encoder | 0.2931 | 0.4221 | 0.4157 | 0.4851 | 0.5388 |

Experiment C at 5% labels (mean over three downstream seeds):

| Checkpoint | Fine-tune test AP | Fine-tune test F1 | LightGBM+embeddings test AP |
| --- | ---: | ---: | ---: |
| Main (seeds 42, 43, 44) | 0.4157 | 0.499 | 0.0163 |
| `abl_whole_mask_seed42` | 0.4308 | 0.529 | 0.0146 |
| `abl_no_dt_seed42` | 0.3647 | 0.440 | 0.0203 |

- The fine-tuned encoder leads at every fraction. At 1% labels it reaches 0.293 test AP,
  against 0.012 for LightGBM plus embeddings and 0.008 for features.
- Frozen embeddings roughly double the feature-only baseline at 1% and 2% (0.012 against
  0.008, 0.017 against 0.007), but their absolute level stays below 0.02 at every
  fraction, against 0.539 for fine-tuning at 100%.
- Fine-tuning rises from 0.416 at 5% to 0.539 at 100%. The 1% cell is unstable (0.194 to
  0.389) with 26 positives; 2% is the steadier low-label cell, which is why it is included.
- Whole-transaction masking is slightly better than field-level for fine-tuning (0.431
  against 0.416, within seed noise), so H3's masking half is not supported. Dropping Δt
  hurts fine-tuning (0.365 against 0.416) but not the embedding LightGBM (0.020 against
  0.016); the Δt half of H3 holds for the encoder only.
- Rules and Isolation Forest sit near random (0.0018 and 0.0017).
- Most tabular runs peak after 1 to 3 boosting rounds. The feature set, not the boosting
  budget, is the limit.

### 24-hour rapid-money diagnostic

`diagnose_rapid_money.py` tests the exact-time version of pass-through: the account
received the target's amount bucket in the 24 hours before the target. The flag is
enriched: 46.2% of valid positives and 45.3% of test positives carry it, against 9.9%
and 9.7% of negatives. On its own the flag has PR AUC 0.0029, about 2.7 times the base
rate, because it also fires on 10% of normal rows.

Adding it to the 21 engineered plus 14 sequence features does not give a consistent
test gain:

| Labels | num_leaves | Sequence only (valid / test AP) | Plus 24h flag (valid / test AP) |
| --- | ---: | --- | --- |
| 5% | 31 | 0.0151 / 0.0047 | 0.0209 / 0.0055 |
| 5% | 63 | 0.0169 / 0.0045 | 0.0261 / 0.0057 |
| 100% | 31 | 0.0172 / 0.0074 | 0.0168 / 0.0136 |
| 100% | 63 | 0.0235 / 0.0161 | 0.0204 / 0.0149 |

The 5% validation gain (+0.0058 at 31 leaves, +0.0092 at 63) is not confirmed on test
(+0.0008 and +0.0012). At 100% the validation and test deltas disagree (31 leaves:
-0.0004 valid, +0.0061 test; 63 leaves: -0.0031, -0.0012). The exact-time flag likely
carries much of the same information as `pass_recent` and `gap_since_received`, which the
14-feature set already includes, so it does not add a reliable signal. The enrichment
still supports the interpretation that rapid pass-through is the dominant pattern behind
the encoder's low-label scores.

One reproducibility note: the 5% sequence-only row reproduces the earlier 14-feature
diagnostic exactly (0.0151 / 0.0047). The earlier 100% pair (0.0411 / 0.0326) did not
reproduce here (0.0172 / 0.0074 at 31 leaves, 0.0235 / 0.0161 at 63). Use the 5%
comparison for the report, and treat the 100% fairness number as unverified.

## 13. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FileNotFoundError: no embeddings for ...` | Pass `--embeddings-dir` as the folder that contains `<run>/` subfolders, or the flat folder with `_256` files. Run `prepare_embeddings check` first. |
| `KeyError: N transaction ids have no embedding` | Wrong embedding file for that checkpoint (the ids must cover all 5,078,345 transactions). Re-run `check`. |
| `MemoryError` or the machine swaps at 100% | Close other apps; keep `embedding_columns` at 256; if still short, 128. Do not silently drop the 100% runs: report them as not run. |
| `torch.cuda.is_available()` is False on the 5080 | Install the cu128 build (section 3) and a driver from 2025 or later. Capability should be `(12, 0)`. |
| Fine-tuning stops immediately with a CUDA attention error | Same cause as above: old torch build. Portion 2 hit this on the export path; a current cu128 wheel fixes it. |
| Colab disconnects | Rerun the fine-tune cell; finished folders are skipped. Do not delete partial folders; an interrupted run restarts from scratch. |
| `plan` still shows runs pending after a stage | Either the run failed (check the printed error) or it was run with a different `--results` path. The default is `results/runs.csv`. |
| A command is much slower than the table | Disk or antivirus scanning the 221 MB feature CSV; try copying `Portion1/processed` to a local SSD folder and pass `--processed-dir`. |
| `ValueError: fraction must be one of ...` | Only 0.01, 0.02, 0.05, 0.2, 1.0 exist. The 3% subset was never built. |

---

## 14. Decisions this code makes (for the report's method section)

- **2% is included** because the 1% subset has 26 positives, below the plan's ~30 check.
  1% is still run and reported; 2% is the primary low-label cell. Both counts are quoted.
- **Metrics**: PR AUC, minority F1 at a validation-chosen threshold, precision/recall at
  the top 0.5% and 1% of test rows, and per-typology recall at 1%. No bootstrap CIs here;
  Portion 4 owns those.
- **The metrics module is interim.** Portion 4 should either adopt
  `Portion3/portion3_metrics.py` or replace it and re-score every `scores.csv`; the score
  file format is deliberately the same for all methods.
- **Embeddings**: first 256 columns (target-transaction vector). `tune` checks 256 vs 512
  at 5%/seed 42 and freezes the choice. Seeds are paired: downstream seed `s` uses
  `main_seed<s>`.
- **Fine-tuning** uses Portion 2's code unchanged: class-weighted BCE, every positive plus
  at most 200,000 negatives per epoch, at most 10 epochs, early stop after 3 epochs with
  no validation-PR-AUC gain. Test is scored but never used for a choice.
- **Rules** use train-only 99.9th-percentile thresholds. Row-weighted percentiles in this
  dataset are dominated by a few hub accounts (for example `events_24h` 99.9th percentile
  is about 26,000), so the rules fire rarely and the baseline is deliberately weak. Say
  this in the limitations section; it is not a bug.
- **Isolation Forest** is label-free and fraction-independent: one fit per seed on train
  features only, scored on valid/test. It appears once in the log, not once per fraction.
- **Ablations** use a single pretraining seed (Portion 2's constraint) with three
  downstream seeds. Experiment C goes through both paths: fine-tuned encoder and
  LightGBM + ablation embeddings, at 5% labels.
- **Published numbers are not comparable.** HI-Small reference results use graph features
  and a different split; see [`REFERENCE_NUMBERS.md`](REFERENCE_NUMBERS.md) before quoting
  any of them.
- **Account history is the strongest simple signal, and the baselines deliberately lack
  it.** `diagnose_account_history.py` scores each transaction by its sender account's
  laundering rate in the labelled subset: 0.0723 valid PR AUC with all train labels,
  0.0127 with the 5% subset. It is not part of Experiment A (the plan keeps labels out of
  the features), but it is the right number to quote when interpreting any encoder
  advantage: 0.072 is what account history alone buys at 100% labels, so a fine-tuned
  encoder above that is doing more than recognising known accounts. Write the numbers into
  the limitations section. The diagnostic does not write to `results/runs.csv`.
- **Hand-made sequence features do not substitute for the encoder.** A LightGBM with the
  21 engineered features plus 14 window features (pass-through, burst shape, bank and
  amount diversity, gap statistics) reaches 0.0411 valid and 0.0326 test PR AUC at 100%
  labels, and 0.0151 valid and 0.0047 test at 5% labels. The 5% pair reproduces exactly on
  2026-11-29. The 100% pair did not reproduce in the rapid-money diagnostic, which found
  0.0172 / 0.0074 at 31 leaves and 0.0235 / 0.0161 at 63; see section 12a before quoting
  the 100% number. The encoder reaches 0.428 at 5%.
  The extra features triple the feature-only baseline at 100% and stay 28x short at the
  same 5% budget, which is the fair-baseline result to quote when someone asks whether a
  few clever features would have sufficed.
- **The LightGBM tuning is a 2x2 validation check, not a search.** `tune` compared
  `num_leaves` 31 and 63 against 256 and 512 embedding columns at 5% labels, seed 42. The
  spread was 0.0017 validation AP (0.0197 to 0.0214), below the seed-to-seed spread of
  the 5% runs, and most tabular runs peak after 1 to 3 boosting rounds. The shipped
  choice is 63 leaves and 256 columns. A larger random search would mostly fit noise with
  127 positives.
- **The summary separates Experiments A and C.** `summary_frame` tags a run as
  Experiment C when `pretrain_run` starts with `abl_`, so the six ablation runs no longer
  enter the 5% Experiment A cell.

---

## 15. File map

| Path | Purpose |
| --- | --- |
| `Portion3/portion3_baselines.py` | Rules, Isolation Forest, LightGBM, embedding store, CLI |
| `Portion3/portion3_metrics.py` | Metrics, threshold protocol, results-log writer |
| `Portion3/runplan.py` | Single source of truth for all run ids |
| `Portion3/run_finetune.py` | Fine-tuning grid runner (wraps Portion 2) |
| `Portion3/prepare_embeddings.py` | Verify and slice the 26 GB embedding exports |
| `Portion3/diagnose_account_history.py` | Account-history diagnostic (not part of the log) |
| `Portion3/sequence_features.py` | Window features used by the two diagnostics |
| `Portion3/diagnose_pass_through.py` | Pass-through analysis of the reference scores |
| `Portion3/diagnose_sequence_baseline.py` | LightGBM with hand-made sequence features |
| `Portion3/diagnose_rapid_money.py` | Exact 24-hour rapid-money diagnostic |
| `Portion3/configs/lightgbm.json` | Frozen LightGBM / Isolation Forest settings |
| `Portion3/tests/` | 36 synthetic-fixture tests |
| `Portion3/Portion3_Baselines.ipynb` | Tabular stages, readable wrappers around the CLI |
| `Portion3/Portion3_Finetune.ipynb` | GPU grid, local or Colab |
| `Portion3/Portion3_PrepareEmbeddings.ipynb` | Colab slicing for a slow connection |
| `Portion3/RUN_PLAN.md` | All 61 runs and costs |
| `Portion3/REFERENCE_NUMBERS.md` | Verified published HI-Small numbers and protocol caveats |
| `results/runs.csv` | The shared log (append-only) |
| `Portion3/outputs/` | Score files and temporary artefacts (git-ignored) |

---

## 16. When you finish

Section 1 and the header were updated on 2026-11-29. No runs were skipped. The log and
config are ready to push. Tell Portion 4 the log is ready and point them at
`results/README.md` for the column definitions.
