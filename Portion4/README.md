# Portion 4 — evaluation and communication

This folder is an additive implementation for the November 30 repository snapshot. It uses Portion 3's metric functions without changing historical scores. Run commands from the repository root. Python 3.10+ recommended. The attached GitHub ZIP contains Git LFS pointers rather than actual processed data and omits Drive exports, so only the committed-results figures/tables have been generated on real project results here.

## 1. Get data and scores (no model retraining)

```powershell
git clone https://github.com/ted-cc6/TabBERT_AML.git
cd TabBERT_AML
git lfs install
git lfs pull
git switch -c portion4
```

If you already have the repository, use your existing clone, update main, and create/switch to your own branch instead. Copy the supplied `Portion4` folder into that clone. Install dependencies in your existing environment:

```powershell
python -m pip install -r Portion4/requirements.txt
python -m pytest Portion4/tests -q
python -m Portion4.figures
```

The data inputs must be the actual files under `Portion1/processed` (`window_index.csv.gz`, `engineered_features.csv.gz`, `transactions_clean.csv.gz`, plus token files for reconstruction). A tiny file beginning `version https://git-lfs.github.com/spec/v1` is not the dataset.

Ask Portion 3 for **all 40 tabular score files** from `Portion3/outputs/scores/`, including `if_seed42.csv.gz`, `if_seed43.csv.gz`, `if_seed44.csv.gz`, plus any training/inference timing logs. The shared Drive `portion2_runs/finetune/` should contain the 21 fine-tune directories (each with `scores.csv`). Do not download 26 GB of embeddings just for analysis. Also obtain the reconstruction files and checkpoints as instructed below.

## 2. Finish reconstruction scoring

Use `Portion2/Portion2_Encoder.ipynb` from the latest main in Colab. Add the shared `TabBERT_AML` folder as a shortcut in My Drive, select GPU runtime, run sections 1, 2 and 2b, skip 3–7, and in section 8 change only:

```python
RECON_RUNS = ["main_seed42", "main_seed43", "main_seed44"]
```

Seed 42 is reported done already; the notebook skips existing files. All three `portion2_runs/main_seedXX/recon_main_seedXX.csv` must contain 1,829,424 rows (965,524 valid; 862,792 test; 1,108 tail). Confirm exact split counts and record actual export runtimes. Download or sync the three CSVs; do not retrain the encoders.

## 3. Run analysis

Example PowerShell, substituting your real Drive paths. Run Experiment B first for rapid feedback; `--bootstrap 0` intentionally skips confidence intervals for this preliminary run.

```powershell
python -m Portion4.analyze --recon-root 'D:\TabBERT_AML\portion2_runs' --tabular-scores 'Portion3\outputs\scores' --only-b --bootstrap 0
python -m Portion4.figures
```

Then run the final evaluation for all available score files (1000 bootstrap replicates per run, CPU intensive):

```powershell
python -m Portion4.analyze --recon-root 'D:\TabBERT_AML\portion2_runs' --tabular-scores 'Portion3\outputs\scores' --finetune-root 'D:\TabBERT_AML\portion2_runs\finetune' --bootstrap 1000 --log-to-shared
python -m Portion4.figures
```

The script requires matching full valid/test coverage and validates historical AP/F1/budget results against the existing log. Missing score paths are reported in `outputs/missing_scores.json`; an empty array means no missing files in the requested run scope. Never interpret missing files as zero metrics. `--log-to-shared` appends new Experiment B run IDs only; omit it if you are still experimenting. Output `experiment_b_runs.csv` is also generated separately. Delete or archive stale generated outputs before changing the protocol; a preliminary `--only-b` run should not overwrite a completed final analysis. The bootstrap CI cache contains individual completed run files, but the current script regenerates them on restart.

## 4. Protocol decisions

- Keep the canonical AP (average precision, not trapezoid PR area), validation-selected F1 threshold, stable ties in window-index order, and top ceil(0.005N)/ceil(0.01N) alert counts. Zero-shot ranking and normalization do not use labels; the F1 operating threshold does use validation labels, so describe it as a retrospective calibrated F1 rather than fully label-free deployment.
- Reconstruction uses the sum of the five supplied field NLLs, with and without normalization. Define causal sender activity as `prior_events_total` (not full-account lifetime counts). Fit two transaction-weighted tertile cutpoints from training rows, then standardize NLL by activity group using unlabeled validation mean/SD; freeze calibration on test. Tied cutpoints may leave an empty group; use global validation mean/SD for empty or constant groups. No test label or score statistics are used in calibration. The groups are transaction-weighted, not unique-account-weighted; large hubs may dominate. This is an implementation choice, not a result.
- Test tail is excluded because its label prevalence differs drastically. All joins use transaction ID and require matching split. Secondary sender-account metrics use maximum score and any positive among scored outgoing transactions in each split; they are retrospective aggregates, not streaming account alerts or all-account/receiver metrics.
- Bootstrap is IID test-transaction resampling, as requested. Thresholds remain fixed, the alert budget is recomputed each replicate, tied scores keep original row order. Report percentile 95% intervals per run, distinct from between-seed SD; do not interpret overlapping intervals as proof of equivalence. Dependence among repeated accounts and laundering patterns may make IID CIs optimistic. No paired significance tests or account-cluster bootstrap currently implemented.
- PR curves average per-seed precision on a fixed recall grid. The error samples include the top 50 false positives by rank (whether or not at a chosen threshold) and all positive transactions missed at the 1% budget, with descriptive profiles. Review these samples manually before making claims. Compare same-currency amounts only.

## 5. Files

- `evaluation.py`: canonical metrics imports, coverage verification, normalization, bootstrap.
- `analyze.py`: Experiment B, per-run CIs, PR curves, error samples and profiles, secondary account metrics, optional shared log append.
- `figures.py`: Figure 1, optional AP curve, Figure 2 and 3 once inputs exist, tables 1–3, per-run CI table.
- `outputs/`: real committed-results figures and tables already included. Large score-dependent outputs should be shared privately, not committed indiscriminately.
- `REPORT_DRAFT.md`: supported results, limitations, remaining work; `LINKEDIN_DRAFT.md`: proposed post, publish only after team review and Experiment B is final.

Before submission: verify `missing_scores.json` is empty in a full run; confirm 61 existing and six reconstruction rows, CI coverage, per-typology figure, PR figure, manual error review, and real hardware/runtime measurements. Ask the team about an unpretrained encoder control; without it the causal pretraining claim remains limited. See the project plan and Portion 2/3 handoffs for original requirements.
