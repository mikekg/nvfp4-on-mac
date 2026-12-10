"""Offline check of the activation-rounding flag: python3 tests/test_cli.py."""

from nvfp4_stream.cli import _parser


def run():
    parser = _parser()
    assert parser.parse_args(["--model", "m"]).round_activations is False
    assert parser.parse_args(["--model", "m", "--round-activations"]).round_activations is True
    print("CLI round-activations default: PASS")


if __name__ == "__main__":
    run()
