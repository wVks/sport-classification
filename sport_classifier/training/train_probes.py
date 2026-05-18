from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser("train_probes")
    p.add_argument("--features", required=True, type=str, help=".npz from dataset_builder")
    p.add_argument("--out-dir", required=True, type=str)
    p.add_argument("--val-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", choices=["sport", "gender", "age", "all"], default="all")
    return p.parse_args(argv)


def split(idx: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(idx)
    n_val = int(round(len(perm) * val_ratio))
    return perm[n_val:], perm[:n_val]


def train_sport(scene: np.ndarray, sport: np.ndarray, sport_classes: List[str],
                seed: int, val_size: float, out_dir: Path) -> Optional[Dict]:
    if scene.shape[1] == 0:
        print("[sport] scene features missing - skip"); return None
    mask = np.array([s in sport_classes and s != "" for s in sport])
    if mask.sum() < 20:
        print(f"[sport] only {int(mask.sum())} labeled samples - skip"); return None

    X = scene[mask]
    y = np.array([sport_classes.index(s) for s in sport[mask]])
    train_idx, val_idx = split(np.arange(len(y)), val_size, seed)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import f1_score, accuracy_score

    pipe = Pipeline([
        ("sc", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(max_iter=2000, C=1.0, multi_class="multinomial",
                                  class_weight="balanced", random_state=seed)),
    ])
    pipe.fit(X[train_idx], y[train_idx])
    val_pred = pipe.predict(X[val_idx])
    macro_f1 = f1_score(y[val_idx], val_pred, average="macro")
    acc = accuracy_score(y[val_idx], val_pred)
    print(f"[sport] val macro_f1={macro_f1:.3f} acc={acc:.3f}")

    import joblib
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": pipe, "classes": sport_classes}, out_dir / "probe_sport.joblib")
    return {"task": "sport", "macro_f1": float(macro_f1), "acc": float(acc),
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx))}


def train_binary(pose: np.ndarray, labels: np.ndarray, classes: Tuple[str, str],
                 seed: int, val_size: float, name: str, out_dir: Path) -> Optional[Dict]:
    if pose.shape[1] == 0:
        print(f"[{name}] pose features missing - skip"); return None
    mask = np.isin(labels, classes)
    if mask.sum() < 30:
        print(f"[{name}] only {int(mask.sum())} labeled samples - skip"); return None

    X = pose[mask]
    y = (labels[mask] == classes[1]).astype(int)  # 1 == positive class
    train_idx, val_idx = split(np.arange(len(y)), val_size, seed)

    try:
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            min_child_samples=10, reg_lambda=1.0, random_state=seed, verbosity=-1,
        )
    except ImportError:
        from sklearn.ensemble import GradientBoostingClassifier
        clf = GradientBoostingClassifier(random_state=seed)

    clf.fit(X[train_idx], y[train_idx])
    val_pred = clf.predict(X[val_idx])
    val_proba = getattr(clf, "predict_proba", lambda _: None)(X[val_idx])
    from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
    macro_f1 = f1_score(y[val_idx], val_pred, average="macro")
    acc = accuracy_score(y[val_idx], val_pred)
    auc = None
    if val_proba is not None and val_proba.shape[1] == 2 and len(set(y[val_idx])) > 1:
        auc = float(roc_auc_score(y[val_idx], val_proba[:, 1]))
    print(f"[{name}] val macro_f1={macro_f1:.3f} acc={acc:.3f} auc={auc}")

    import joblib
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "classes": list(classes)}, out_dir / f"probe_{name}.joblib")
    return {"task": name, "macro_f1": float(macro_f1), "acc": float(acc),
            "auc": auc, "n_train": int(len(train_idx)), "n_val": int(len(val_idx))}


def main(argv=None) -> int:
    args = parse_args(argv)
    data = np.load(args.features, allow_pickle=True)
    scene = data["scene"]
    pose = data["pose"]
    sport = data["sport"]
    gender = data["gender"]
    age = data["age_group"]
    sport_classes = list(data["sport_classes"])
    out_dir = Path(args.out_dir)

    print(f"loaded {len(sport)} samples, scene_dim={scene.shape[1]}, pose_dim={pose.shape[1]}")
    print("sport label counts:", Counter([s for s in sport if s]).most_common())
    print("gender label counts:", Counter([s for s in gender if s]).most_common())
    print("age label counts:", Counter([s for s in age if s]).most_common())

    summary: List[Dict] = []
    if args.task in ("sport", "all"):
        r = train_sport(scene, sport, sport_classes, args.seed, args.val_size, out_dir)
        if r: summary.append(r)
    if args.task in ("gender", "all"):
        r = train_binary(pose, gender, ("female", "male"), args.seed, args.val_size, "gender", out_dir)
        if r: summary.append(r)
    if args.task in ("age", "all"):
        r = train_binary(pose, age, ("youth", "adult"), args.seed, args.val_size, "age", out_dir)
        if r: summary.append(r)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
