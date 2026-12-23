import argparse

from d1ft.config import load_config
from d1ft.pipeline import evaluate_run


def main():
    ap = argparse.ArgumentParser(description="Evaluate a finished run on a JSONL file with gold labels.")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-dir", required=True, help="e.g. outputs/run_v1")
    ap.add_argument("--data", required=True, help="JSONL with state/questions/gold (or raw + adapter)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    evaluate_run(cfg, args.run_dir, args.data, args.out)


if __name__ == "__main__":
    main()