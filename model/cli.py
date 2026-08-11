"""CLI entrypoint for runtime bundle inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from model.predict import load_bundle, predict_text


def _load_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        text = args.text
    elif args.input_file is not None:
        text = Path(args.input_file).read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        raise SystemExit("Provide input via --text, --input-file, or stdin.")

    text = str(text).strip()
    if not text:
        raise SystemExit("Input text is empty.")
    return text


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a saved BNN bundle on one text input.")
    parser.add_argument("--bundle", required=True, help="Saved runtime bundle path.")
    parser.add_argument("--text", help="Raw text to score.")
    parser.add_argument("--input-file", help="UTF-8 text file to score.")
    parser.add_argument(
        "--mc-samples",
        type=int,
        default=None,
        help="Optional Monte Carlo sample override.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    loaded_model = load_bundle(args.bundle)
    result = predict_text(_load_text(args), loaded_model, mc_samples=args.mc_samples)
    print(f"Human percent: {result['human_percent']:.2f}%")
    print(f"AI percent: {result['ai_percent']:.2f}%")


if __name__ == "__main__":
    main()
