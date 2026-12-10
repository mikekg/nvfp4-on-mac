"""Offline check of the option defaults: python3 tests/test_cli.py."""

from nvfp4_stream.cli import _parser


def run():
    """Check the defaults of the options that change how a model computes."""
    parser = _parser()
    assert parser.parse_args(["--model", "m"]).round_activations is False
    assert (
        parser.parse_args(["--model", "m", "--round-activations"]).round_activations
        is True
    )
    assert parser.parse_args(["--model", "m"]).compile_model is False
    assert parser.parse_args(["--model", "m", "--compile-model"]).compile_model is True
    assert parser.parse_args(["--model", "m"]).fp8_kernels is True
    assert parser.parse_args(["--model", "m", "--no-fp8-kernels"]).fp8_kernels is False
    assert parser.parse_args(["--model", "m"]).model_file is None
    assert str(parser.parse_args(["--model", "m", "--model-file", "f.py"]).model_file) == "f.py"
    print("CLI option defaults: PASS")


if __name__ == "__main__":
    run()
