from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config_loader import build_cascade_config, load_yaml
from .pipeline.cascade import SportVideoCascade


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser("sport_classifier")
    p.add_argument("--video", required=True, type=str, help="Path to input video file")
    p.add_argument("--config", required=False, type=str,
                   default=str(Path(__file__).parent / "configs" / "tier3_cpu.yaml"),
                   help="Path to YAML config (tier1/2/3/4)")
    p.add_argument("--output", required=False, type=str, default="-",
                   help="Output JSON path or '-' for stdout")
    p.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    p.add_argument("--viz-out", required=False, type=str, default=None,
                   help="If given, write annotated debug video to this mp4 path")
    return p.parse_args(argv)


def run(video: str, config: str, output: str = "-", pretty: bool = False,
        viz_out: str = None) -> int:
    cfg_path = Path(config)
    if not cfg_path.exists():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        return 2
    if not Path(video).exists():
        print(f"Video not found: {video}", file=sys.stderr)
        return 2

    yaml_cfg = load_yaml(cfg_path)
    cascade_cfg = build_cascade_config(yaml_cfg)
    pipeline = SportVideoCascade(cascade_cfg)

    t = time.perf_counter()
    result = pipeline.run(video, viz_out=viz_out)
    elapsed = time.perf_counter() - t

    payload = result.to_dict()
    payload["video"] = video
    payload["wall_time_sec"] = round(float(elapsed), 3)
    payload["tier"] = yaml_cfg.get("tier")
    if viz_out:
        payload["viz_out"] = viz_out

    js = json.dumps(payload, indent=2 if pretty else None, ensure_ascii=False)
    if output == "-":
        print(js)
    else:
        Path(output).write_text(js, encoding="utf-8")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    return run(args.video, args.config, args.output, args.pretty, args.viz_out)


if __name__ == "__main__":
    import gc
    import os

    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        gc.collect()
    except Exception:
        pass
    os._exit(int(rc) if rc is not None else 0)
