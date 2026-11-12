"""Command-line entry point. The only module that wires capture, engine and display."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (stub; real options arrive with CLI wiring)."""
    return argparse.ArgumentParser(
        prog="dg-link-helper",
        description="Private in-call copilot: shows answer/link cards to the Deepgram rep.",
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and print help (placeholder until wiring is implemented)."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
