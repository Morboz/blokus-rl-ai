#!/usr/bin/env python3
"""
Model evaluation script for Blokus AlphaZero AI
"""

import argparse
import sys
from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file) as f:
        config = yaml.safe_load(f)

    return config


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description="Evaluate Blokus AlphaZero AI")
    parser.add_argument(
        "--model", type=str, required=True, help="Path to trained model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/evaluation/standard.yaml",
        help="Path to evaluation configuration",
    )
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=None,
        help="List of opponents to evaluate against",
    )
    parser.add_argument(
        "--games", type=int, default=50, help="Number of games per opponent"
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output directory for results"
    )

    args = parser.parse_args()

    try:
        # Load configuration
        config = load_config(args.config)
        print(f"Loaded configuration from: {args.config}")

        # TODO: Implement evaluation pipeline
        print(f"Evaluating model: {args.model}")
        print("Evaluation pipeline not yet implemented")
        print("Configuration:", config)

        if args.opponents:
            print(f"Opponents: {args.opponents}")

        print(f"Games per opponent: {args.games}")

        if args.output:
            print(f"Output directory: {args.output}")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
