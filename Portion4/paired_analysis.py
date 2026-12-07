from pathlib import Path
import numpy as np
import pandas as pd
from Portion4.evaluation import align_scores, normalize_activity

p = Path("Portion1/processed")
out = Path("Portion4/outputs")

targets = pd.read_csv(
    p / "window_index.csv.gz",
    usecols=["transaction_id", "split", "is_laundering"]
)

features = pd.read_csv(
    p / "engineered_features.csv.gz",
    usecols=[
        "transaction_id", "split", "prior_events_total",
        "events_1h", "events_24h",
        "distinct_counterparties_24h",
        "previous_event_gap_min"
    ]
)

train = features.loc[
    features.split.eq("train"), "prior_events_total"
].to_numpy()

targets = targets[targets.split.isin(["valid", "test"])].merge(
    features, on=["transaction_id", "split"],
    validate="one_to_one", sort=False
)

logs = pd.read_csv(out / "experiment_b_runs.csv").set_index("run_id")
records = []
profiles = []

def prepare(y, s, threshold):
    order = np.argsort(-s, kind="stable")
    yy, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(y)-1]
    selected = ss >= threshold
    return order, yy, ends, selected

def metrics(prepared, weights):
    order, y, ends, selected = prepared
    w = weights[order]
    total = np.cumsum(w)
    pos = np.cumsum(w * y)
    p = pos[-1]

    tp = pos[ends]
    count = total[ends]
    precision = np.divide(
        tp, count, out=np.zeros(len(tp)), where=count > 0
    )

    ap = np.sum(np.diff(tp, prepend=0) * precision) / p if p else 0

    hits = np.dot(w[selected], y[selected])
    denom = w[selected].sum() + p
    f1 = 2 * hits / denom if denom else 0

    k = int(np.ceil(.01 * len(y)))
    j = np.searchsorted(total, k)
    before = total[j-1] if j else 0
    h = (pos[j-1] if j else 0) + (k-before)*y[j]

    return np.array([ap, f1, h/p if p else 0])

for seed in [42, 43, 44]:
    print(f"Paired bootstrap: seed {seed}", flush=True)

    run = f"main_seed{seed}"
    scores = pd.read_csv(
        Path("portion2_runs") / run / f"recon_{run}.csv",
        usecols=["transaction_id", "split", "nll_sum"]
    )

    frame = align_scores(targets, scores, "nll_sum")
    frame, _ = normalize_activity(frame, train)
    t = frame[frame.split.eq("test")]

    y = t.is_laundering.to_numpy(dtype=np.int64)
    raw = t.nll_sum.to_numpy()
    norm = t.normalized_score.to_numpy()

    a = prepare(y, raw, logs.loc[f"recon_raw_seed{seed}", "threshold"])
    b = prepare(y, norm, logs.loc[f"recon_normalized_seed{seed}", "threshold"])

    # Compare false-positive activity profiles.
    for method, score in [("raw", raw), ("normalized", norm)]:
        rank = np.argsort(-score, kind="stable")
        fp = t.iloc[rank[y[rank] == 0][:50]]

        for col in [
            "prior_events_total", "events_1h", "events_24h",
            "distinct_counterparties_24h", "previous_event_gap_min"
        ]:
            profiles.append({
                "seed": seed, "method": method, "feature": col,
                "median": fp[col].median(), "p90": fp[col].quantile(.9)
            })

    rng = np.random.default_rng(2026)
    differences = []

    for i in range(1000):
        w = np.bincount(
            rng.integers(len(y), size=len(y)), minlength=len(y)
        )

        differences.append(metrics(b, w) - metrics(a, w))

        if (i+1) % 100 == 0:
            print(f"  {i+1}/1000", flush=True)

    d = np.asarray(differences)
    ones = np.ones(len(y), dtype=np.int64)
    observed = metrics(b, ones) - metrics(a, ones)

    for j, metric in enumerate(["AP", "F1", "Recall@1%"]):
        lo, hi = np.quantile(d[:, j], [.025, .975])
        records.append({
            "seed": seed, "metric": metric,
            "observed_delta": observed[j],
            "lower_95": lo, "upper_95": hi,
            "excludes_zero": bool(lo > 0 or hi < 0)
        })

    pd.DataFrame(records).to_csv(
        out / "paired_bootstrap.csv", index=False
    )
    pd.DataFrame(profiles).to_csv(
        out / "normalization_error_profiles.csv", index=False
    )

print(pd.DataFrame(records).to_string(index=False))
