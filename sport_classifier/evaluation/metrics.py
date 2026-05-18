from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser("metrics")
    p.add_argument("--pred", required=True, type=str)
    p.add_argument("--gt", required=True, type=str)
    p.add_argument("--out", required=True, type=str)
    return p.parse_args(argv)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def join(pred: List[Dict[str, str]], gt: List[Dict[str, str]]) -> List[Dict[str, str]]:
    gt_map = {row["video"]: row for row in gt}
    rows: List[Dict[str, str]] = []
    for p in pred:
        g = gt_map.get(p["video"])
        if g is None:
            continue
        merged = dict(p)
        for k in ("sport", "gender", "age_group"):
            merged[f"gt_{k}"] = g.get(k, "")
        rows.append(merged)
    return rows


def macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    classes = sorted(set(y_true) | set(y_pred))
    if not classes:
        return 0.0
    f1s = []
    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0); continue
        prec = tp / (tp + fp); rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s))


def confusion(y_true: List[str], y_pred: List[str]) -> Dict[str, Dict[str, int]]:
    classes = sorted(set(y_true) | set(y_pred))
    out: Dict[str, Dict[str, int]] = {c: {c2: 0 for c2 in classes} for c in classes}
    for t, p in zip(y_true, y_pred):
        out[t][p] += 1
    return out


def ece(confidences: List[float], correct: List[int], n_bins: int = 10) -> float:
    """Expected Calibration Error, weighted by bin size."""
    if not confidences:
        return 0.0
    confs = np.array(confidences); corrects = np.array(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0; n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs < hi if i < n_bins - 1 else confs <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = corrects[mask].mean()
        bin_conf = confs[mask].mean()
        e += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(e)


def task_metrics(rows: List[Dict[str, str]], task: str, conf_col: str) -> Dict:
    y_true = [r[f"gt_{task}"] for r in rows]
    y_pred = [r[task if task != "age_group" else "age"] for r in rows]
    valid = [(t, p, float(r[conf_col])) for r, t, p in zip(rows, y_true, y_pred) if t]
    if not valid:
        return {"n": 0}
    yt = [v[0] for v in valid]; yp = [v[1] for v in valid]; conf = [v[2] for v in valid]
    correct = [int(t == p) for t, p in zip(yt, yp)]
    return {
        "n": len(yt),
        "accuracy": float(np.mean(correct)),
        "macro_f1": macro_f1(yt, yp),
        "confusion": confusion(yt, yp),
        "ece": ece(conf, correct),
    }


def speed_stats(rows: List[Dict[str, str]]) -> Dict:
    times = [float(r["wall_time_sec"]) for r in rows if r.get("wall_time_sec")]
    if not times:
        return {}
    arr = np.array(times)
    return {
        "n": int(len(arr)),
        "mean_sec": float(arr.mean()),
        "p50_sec": float(np.percentile(arr, 50)),
        "p95_sec": float(np.percentile(arr, 95)),
        "p99_sec": float(np.percentile(arr, 99)),
        "max_sec": float(arr.max()),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    pred = read_csv(Path(args.pred))
    gt = read_csv(Path(args.gt))
    rows = join(pred, gt)
    if not rows:
        print("no overlap between pred and gt", file=sys.stderr)
        return 1

    report = {
        "n": len(rows),
        "sport": task_metrics(rows, "sport", "sport_conf"),
        "gender": task_metrics(rows, "gender", "gender_conf"),
        "age_group": task_metrics(rows, "age_group", "age_conf"),
        "speed": speed_stats(rows),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sport"}, indent=2))
    print(f"sport: macro_f1={report['sport'].get('macro_f1', 0):.3f}, "
          f"acc={report['sport'].get('accuracy', 0):.3f}, "
          f"ece={report['sport'].get('ece', 0):.3f}")
    print(f"full report -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
