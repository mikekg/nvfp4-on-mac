"""Offline check of the option defaults: python3 tests/test_cli.py."""

from nvfp4_stream.cli import _parser, default_model_file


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
    assert (
        str(parser.parse_args(["--model", "m", "--model-file", "f.py"]).model_file)
        == "f.py"
    )
    # model_files.json: a model directory name selects its default model file.
    bolt = default_model_file("NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB")
    assert bolt.parts[-2:] == ("third_party", "nemotron_bolt.py") and bolt.is_absolute()
    assert default_model_file("NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4") is None
    print("CLI option defaults: PASS")


if __name__ == "__main__":
    run()
