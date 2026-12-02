"""Command-line entry point."""

from __future__ import annotations

import argparse

from src.experiment import DEFAULT_SEEDS, run_experiment

import warnings
warnings.filterwarnings("ignore")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elliptic-fraud",
        description="Temporal illicit-transaction classification on the Elliptic Bitcoin graph.",
    )
    parser.add_argument("--data-dir", default="data", help="PyG dataset root (default: data).")
    parser.add_argument("--output-dir", default="outputs", help="Artifact directory (default: outputs).")
    parser.add_argument(
        "--models",
        default="all",
        help="Comma-separated subset of: classical,graphsage,node2vec,h2gcn (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run a single seed (overrides --seeds).",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help=f"Comma-separated RNG seeds (default: {','.join(str(s) for s in DEFAULT_SEEDS)}).",
    )
    parser.add_argument("--graphsage-epochs", type=int, default=20)
    parser.add_argument("--h2gcn-epochs", type=int, default=20)
    parser.add_argument("--node2vec-epochs", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    valid = {"classical", "graphsage", "node2vec", "h2gcn"}
    requested = tuple(item.strip().lower() for item in args.models.split(",") if item.strip())
    if args.models.strip().lower() == "all":
        requested = ("classical", "graphsage", "node2vec", "h2gcn")
    unknown = set(requested) - valid
    if unknown:
        raise SystemExit(f"Unknown model group(s): {', '.join(sorted(unknown))}. Choose from {sorted(valid)}.")
    if not requested:
        raise SystemExit("Choose at least one model group.")
    seeds = tuple(int(item.strip()) for item in args.seeds.split(",") if item.strip())
    if not seeds:
        raise SystemExit("Provide at least one seed.")
    run_experiment(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        models=requested,
        seed=args.seed,
        seeds=seeds,
        graphsage_epochs=args.graphsage_epochs,
        node2vec_epochs=args.node2vec_epochs,
        h2gcn_epochs=args.h2gcn_epochs,
    )


if __name__ == "__main__":
    main()
