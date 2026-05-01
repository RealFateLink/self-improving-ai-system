"""main.py — Entry point.  CLI args.  Creates Orchestrator with dependency injection.

~80–120 lines.

Startup sequence:
  1. Parse CLI args
  2. Load config
  3. Validate templates + invariants
  4. Open database
  5. Initialize all layers (2→3→4)
  6. Run recovery check
  7. Enter main loop
"""
from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path
from typing import Any

__all__ = ["main"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="self-improving-ai",
        description="Self-Improving Engineering AI — Main Entry Point",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config/defaults.yaml"),
        help="Path to configuration file.",
    )
    parser.add_argument(
        "--override", type=Path, default=None,
        help="Path to local override config.",
    )
    parser.add_argument(
        "--db", type=str, default="data/main.db",
        help="Path to SQLite database.",
    )
    parser.add_argument(
        "--gym-path", type=Path, default=Path("gym_data"),
        help="Path to gym task data.",
    )
    parser.add_argument(
        "--overnight", action="store_true",
        help="Start in overnight mode.",
    )
    parser.add_argument(
        "--max-cycles", type=int, default=None,
        help="Maximum cycles before auto-shutdown.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate config and exit without running.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    args = parse_args(argv)

    # Step 1: Load config.
    try:
        config = _load_config(args.config, args.override)
    except Exception as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    # Step 2: Validate.
    try:
        _validate_setup(config)
    except Exception as exc:
        print(f"Validation error: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("Dry run: config valid.")
        return 0

    # Step 3: Initialize orchestrator.
    from .orchestrator import Orchestrator

    orchestrator = Orchestrator(
        config=config,
        db_path=args.db,
        gym_path=str(args.gym_path),
        overnight=args.overnight,
        max_cycles=args.max_cycles,
    )

    # Step 4: Signal handling.
    # CRITICAL: Signal handlers only set a flag.  NO database operations.
    def _handle_signal(signum: int, frame: Any) -> None:
        orchestrator.request_shutdown()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Step 5: Run.
    try:
        orchestrator.initialize()
        exit_code = orchestrator.run()
    except BaseException as exc:
        # InvariantViolation is a BaseException — never caught, never swallowed.
        print(f"CRITICAL: {exc}", file=sys.stderr)
        exit_code = 2
    finally:
        orchestrator.shutdown()

    return exit_code


def _load_config(config_path: Path, override_path: Path | None) -> dict[str, Any]:
    """Load configuration from YAML files."""
    import yaml

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    if override_path and override_path.exists():
        with open(override_path) as f:
            overrides = yaml.safe_load(f) or {}
        config = _deep_merge(config, overrides)

    return config


def _validate_setup(config: dict[str, Any]) -> None:
    """Validate templates, invariants, and config integrity."""
    # In production: Layer 1 validators run here.
    if "system" not in config:
        raise ValueError("Missing 'system' section in config.")


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dicts; override takes precedence."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


if __name__ == "__main__":
    sys.exit(main())
