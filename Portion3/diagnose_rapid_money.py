"""Diagnostic: does an exact 24-hour rapid-money flag add signal?

The 21 engineered features average amounts over 24 hours, which washes out the
received-then-sent match that the pass-through diagnostic found. `pass_recent` in
sequence_features.py tests the same idea but counts the last five events rather than
elapsed time. This script tests the time-exact version: the account received the
target's amount bucket within the last 24 hours.

It reports the flag's prevalence and PR AUC on valid/test, then trains two LightGBM
models per label fraction under identical settings: the 21 engineered plus 14 sequence
features, and the same set plus rapid_money_24h and the minutes since the match. The
delta is the value of the time-exact feature.

This is a diagnostic. It does not touch results/runs.csv or the frozen Experiment A/C
grid. Writes Portion3/outputs/rapid_money_diagnostic.json.

    python Portion3/diagnose_rapid_money.py
    python Portion3/diagnose_rapid_money.py --fractions 0.05 1.0 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from Portion3 import portion3_metrics as metrics  # noqa: E402
from Portion3 import portion3_baselines as pb  # noqa: E402
from Portion3 import sequence_features  # noqa: E402


def flag_stats(labels: np.ndarray, flag: np.ndarray) -> dict:
    y = np.asarray(labels, dtype=np.int8)
    f = np.asarray(flag, dtype=bool)
    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "prevalence_positives": float(f[y == 1].mean()) if y.sum() else 0.0,
        "prevalence_negatives": float(f[y == 0].mean()) if (y == 0).sum() else 0.0,
        "pr_auc_of_flag": float(metrics.pr_auc(y, f.astype(np.int8))),
        "flag_positive_count": int(f.sum()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=REPO_ROOT / "Portion1" / "processed")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "Portion3" / "configs" / "lightgbm.json")
    parser.add_argument("--fractions", nargs="+", type=float, default=[1.0, 0.05])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--max-rounds", type=int, default=400)
    parser.add_argument("--num-leaves", type=int, default=None,
                        help="override num_leaves (use 31 to match the earlier 14-feature diagnostic)")
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--out", type=Path,
                        default=REPO_ROOT / "Portion3" / "outputs" / "rapid_money_diagnostic.json")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    data = pb.load_data(args.processed_dir)
    windows = pd.read_csv(
        Path(args.processed_dir) / "window_index.csv.gz",
        usecols=["transaction_id", "target_event_index", "window_start_index"],
        dtype={"transaction_id": "int64"},
    )
    order = pd.Index(windows.transaction_id).get_indexer(data.ids)
    if (order < 0).any():
        raise SystemExit("window_index and features disagree on transaction ids")
    windows = windows.iloc[order]
    starts = windows.window_start_index.to_numpy()
    targets = windows.target_event_index.to_numpy()

    tokens = np.load(Path(args.processed_dir) / "event_tokens.npz")["tokens"]
    timestamps = pd.read_csv(
        Path(args.processed_dir) / "events_meta.csv.gz", usecols=["timestamp_minute"]
    ).timestamp_minute.to_numpy(np.int64)
    if len(timestamps) != len(tokens):
        raise SystemExit(f"events_meta has {len(timestamps):,} rows but tokens has {len(tokens):,}")

    seq = sequence_features.build_features(tokens, starts, targets)
    rapid = sequence_features.build_rapid_money(tokens, timestamps, starts, targets, hours=args.hours)
    print(f"built {len(sequence_features.FEATURE_NAMES)} sequence and "
          f"{len(sequence_features.RAPID_FEATURE_NAMES)} rapid-money features in "
          f"{time.perf_counter() - start:.0f}s", flush=True)

    X_base = np.empty((len(data.ids), data.n_features + len(sequence_features.FEATURE_NAMES)), dtype=np.float32)
    X_base[:, : data.n_features] = data.features
    for j, name in enumerate(sequence_features.FEATURE_NAMES):
        X_base[:, data.n_features + j] = seq[name]
    X_rapid = np.column_stack([rapid[name] for name in sequence_features.RAPID_FEATURE_NAMES]).astype(np.float32)

    valid, test = data.valid_positions, data.test_positions
    config = pb._config(args.config)
    if args.num_leaves is not None:
        config["num_leaves"] = args.num_leaves
    report: dict = {
        "definition": f"received event with the target's amount bucket in the previous {args.hours} hours",
        "hours": args.hours,
        "seed": args.seed,
        "num_leaves": int(config["num_leaves"]),
        "flag_stats": {
            "valid": flag_stats(data.labels[valid], X_rapid[valid, 0]),
            "test": flag_stats(data.labels[test], X_rapid[test, 0]),
        },
        "models": [],
        "note": "diagnostic only; not in results/runs.csv",
        "created_at": metrics.utc_now(),
        "git_commit": metrics.git_revision(REPO_ROOT),
    }
    for split, entry in report["flag_stats"].items():
        print(f"{split}: {entry['positives']} positives, rapid_money_{args.hours}h prevalence "
              f"{entry['prevalence_positives']:.3f} (positives) / {entry['prevalence_negatives']:.4f} "
              f"(negatives), PR AUC {entry['pr_auc_of_flag']:.5f}")

    num_threads = args.num_threads or (os.cpu_count() or 4)
    for fraction in args.fractions:
        subset = pb.load_label_subset(args.processed_dir, fraction, args.seed)
        positions = pd.Index(data.ids).get_indexer(subset.transaction_id.to_numpy())
        if (positions < 0).any():
            raise SystemExit("label subset ids missing from window_index")
        y_train = subset.is_laundering.to_numpy(np.int8)
        variants = {
            "sequence_only": X_base,
            "plus_rapid_money_24h": np.hstack([X_base, X_rapid]),
        }
        result = {"fraction": fraction, "seed": args.seed, "variants": {}}
        for name, X in variants.items():
            train_start = time.perf_counter()
            booster, best_iteration = pb.train_lightgbm(
                X[positions], y_train, X[valid], data.labels[valid],
                data.cat_indices, config, num_threads, args.seed, args.max_rounds,
            )
            valid_scores = pb.predict(booster, X[valid], best_iteration)
            test_scores = pb.predict(booster, X[test], best_iteration)
            summary = metrics.evaluate_scores(
                data.labels[valid], valid_scores, data.labels[test], test_scores, data.typology[test]
            )
            summary.update({
                "features": int(X.shape[1]),
                "best_iteration": best_iteration,
                "train_s": round(time.perf_counter() - train_start, 1),
            })
            result["variants"][name] = summary
        base = result["variants"]["sequence_only"]
        plus = result["variants"]["plus_rapid_money_24h"]
        result["delta_valid_ap"] = plus["valid_ap"] - base["valid_ap"]
        result["delta_test_ap"] = plus["test_ap"] - base["test_ap"]
        report["models"].append(result)
        print(
            f"fraction {fraction:.0%}: sequence_only valid {base['valid_ap']:.4f} / test {base['test_ap']:.4f}; "
            f"+rapid_money_{args.hours}h valid {plus['valid_ap']:.4f} / test {plus['test_ap']:.4f}; "
            f"delta valid {result['delta_valid_ap']:+.4f}, test {result['delta_test_ap']:+.4f}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
