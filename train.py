import argparse

from d1ft.config import load_config
from d1ft.pipeline import run_training


def main():
    ap = argparse.ArgumentParser(description="Fine-tune D1-Omni for tool routing (resumable).")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value",
                    help="override a config value, e.g. --set train.epochs=2")
    ap.add_argument("--smoke", action="store_true", help="tiny quick run (1 epoch, small subsets)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.smoke:
        cfg.enable_smoke()
    run_training(cfg)


if __name__ == "__main__":
    main()