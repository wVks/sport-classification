from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config_loader import build_cascade_config, load_yaml
from .pipeline.cascade import SportVideoCascade

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

_MP_PIPELINE: Optional[SportVideoCascade] = None
_MP_TIER: Any = None


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser("sport_classifier_batch")
    p.add_argument("--videos-dir", required=True, type=str)
    p.add_argument("--out-dir", required=True, type=str)
    p.add_argument(
        "--config",
        required=False,
        type=str,
        default=str(Path(__file__).parent / "configs" / "tier3_cpu.yaml"),
    )
    p.add_argument("--viz-dir", required=False, type=str, default=None)
    p.add_argument("--manifest", required=False, type=str, default=None)
    p.add_argument("--limit", required=False, type=int, default=None)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel processes. Each loads full models (~2-4 GB RAM). Default 1.",
    )
    return p.parse_args(argv)


def find_videos(videos_dir: Path) -> List[Path]:
    files: List[Path] = []
    for ext in VIDEO_EXTS:
        files.extend(videos_dir.rglob(f"*{ext}"))
    return sorted(set(files))


def _mp_init(cfg_path: str) -> None:
    global _MP_PIPELINE, _MP_TIER
    yaml_cfg = load_yaml(Path(cfg_path))
    _MP_TIER = yaml_cfg.get("tier")
    _MP_PIPELINE = SportVideoCascade(build_cascade_config(yaml_cfg))


def _mp_one(job: Tuple[str, str, str, Optional[str]]) -> Dict[str, Any]:
    assert _MP_PIPELINE is not None
    rel, v_abs, j_abs, vz_abs = job
    v_path = Path(v_abs)
    out_json = Path(j_abs)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    viz_out = None
    if vz_abs:
        vp = Path(vz_abs)
        vp.parent.mkdir(parents=True, exist_ok=True)
        viz_out = str(vp)
    t0 = time.perf_counter()
    try:
        result = _MP_PIPELINE.run(str(v_path), viz_out=viz_out)
        elapsed = time.perf_counter() - t0
        payload = result.to_dict()
        payload["video"] = rel.replace("\\", "/")
        payload["wall_time_sec"] = round(elapsed, 3)
        payload["tier"] = _MP_TIER
        if viz_out:
            payload["viz_out"] = viz_out
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "rel": rel,
            "payload": payload,
            "elapsed": elapsed,
            "err": "",
        }
    except Exception as e:
        return {
            "ok": False,
            "rel": rel,
            "payload": None,
            "elapsed": time.perf_counter() - t0,
            "err": str(e),
        }


def _build_jobs(
    videos: List[Path],
    videos_dir: Path,
    out_dir: Path,
    viz_dir: Optional[Path],
    skip_existing: bool,
) -> Tuple[List[Tuple[str, str, str, Optional[str]]], int]:
    jobs: List[Tuple[str, str, str, Optional[str]]] = []
    n_skip = 0
    for v in videos:
        rel = str(v.relative_to(videos_dir))
        j_path = out_dir / Path(rel).with_suffix(".json")
        vz_path: Optional[str] = None
        if viz_dir is not None:
            vz_path = str(viz_dir / Path(rel).with_suffix(".mp4"))
        if skip_existing and j_path.exists():
            print(f"[skip] {rel}", flush=True)
            n_skip += 1
            continue
        jobs.append((rel, str(v.resolve()), str(j_path.resolve()), vz_path))
    return jobs, n_skip


def _manifest_row(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "video": payload["video"],
        "sport": payload["sport"]["label"],
        "sport_conf": payload["sport"]["confidence"],
        "gender": payload["gender"]["label"],
        "gender_conf": payload["gender"]["confidence"],
        "age": payload["age_group"]["label"],
        "age_conf": payload["age_group"]["confidence"],
        "wall_time_sec": payload["wall_time_sec"],
        "stage": payload.get("cascade_stage"),
        "n_valid_frames": payload["flags"].get("n_valid_frames"),
        "insufficient_data": payload["flags"].get("insufficient_data", False),
    }


def run(args: argparse.Namespace) -> int:
    videos_dir = Path(args.videos_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    cfg_path = Path(args.config).resolve()
    viz_dir = Path(args.viz_dir).resolve() if args.viz_dir else None

    out_dir.mkdir(parents=True, exist_ok=True)
    if viz_dir is not None:
        viz_dir.mkdir(parents=True, exist_ok=True)

    if not videos_dir.exists():
        print(f"Videos dir not found: {videos_dir}", file=sys.stderr)
        return 2
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        return 2

    yaml_cfg = load_yaml(cfg_path)
    tier = yaml_cfg.get("tier")

    videos = find_videos(videos_dir)
    if args.limit:
        videos = videos[: int(args.limit)]
    if not videos:
        print("No videos found.", file=sys.stderr)
        return 1

    jobs, n_skipped = _build_jobs(
        videos, videos_dir, out_dir, viz_dir, args.skip_existing
    )
    if not jobs:
        print(f"nothing to do (skipped {n_skipped}, scanned {len(videos)} files)")
        return 0
    manifest_rows: List[Dict[str, Any]] = []
    n_done = 0
    n_err = 0
    t_start = time.perf_counter()
    workers = max(1, int(args.workers))

    if workers == 1:
        pipeline = SportVideoCascade(build_cascade_config(yaml_cfg))
        for rel, v_abs, j_abs, vz_abs in jobs:
            v_path = Path(v_abs)
            out_json = Path(j_abs)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            viz_out = Path(vz_abs) if vz_abs else None
            if viz_out is not None:
                viz_out.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            try:
                result = pipeline.run(
                    str(v_path),
                    viz_out=str(viz_out) if viz_out else None,
                )
                elapsed = time.perf_counter() - t0
                payload = result.to_dict()
                payload["video"] = rel.replace("\\", "/")
                payload["wall_time_sec"] = round(elapsed, 3)
                payload["tier"] = tier
                if viz_out:
                    payload["viz_out"] = str(viz_out)
                out_json.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                manifest_rows.append(_manifest_row(payload))
                n_done += 1
                print(
                    f"[{n_done}/{len(jobs)}] {rel} -> "
                    f"{payload['sport']['label']} ({payload['sport']['confidence']:.2f}) "
                    f"{elapsed:.1f}s",
                    flush=True,
                )
            except Exception as e:
                n_err += 1
                print(f"[err] {rel}: {e}", file=sys.stderr, flush=True)
    else:
        print(f"workers={workers} (each loads models once)", flush=True)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_mp_init,
            initargs=(str(cfg_path),),
        ) as pool:
            futs = {pool.submit(_mp_one, job): job[0] for job in jobs}
            for fut in as_completed(futs):
                rel = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    n_err += 1
                    print(f"[err] {rel}: {e}", file=sys.stderr, flush=True)
                    continue
                if not r["ok"]:
                    n_err += 1
                    print(f"[err] {r['rel']}: {r['err']}", file=sys.stderr, flush=True)
                    continue
                n_done += 1
                p = r["payload"]
                assert p is not None
                manifest_rows.append(_manifest_row(p))
                print(
                    f"[{n_done}/{len(jobs)}] {r['rel']} -> "
                    f"{p['sport']['label']} ({p['sport']['confidence']:.2f}) "
                    f"{r['elapsed']:.1f}s",
                    flush=True,
                )

    if args.manifest and manifest_rows:
        m_path = Path(args.manifest)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(manifest_rows[0].keys())
        with open(m_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(manifest_rows)
        print(f"manifest: {m_path}")

    sec = time.perf_counter() - t_start
    print(
        f"done ok={n_done} err={n_err} total={sec:.1f}s "
        f"(avg {sec / max(n_done, 1):.2f}s per finished video)",
        flush=True,
    )
    return 0 if n_err == 0 else 1


def main(argv: Optional[List[str]] = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    import gc

    rc = main()
    try:
        gc.collect()
    except Exception:
        pass
    os._exit(int(rc) if rc is not None else 0)
