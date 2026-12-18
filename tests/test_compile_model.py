"""Offline check of compiled decode: python3 tests/test_compile_model.py."""

import mlx.core as mx
from mlx_lm.models import nemotron_h

from nvfp4_stream.compile_model import enable_model_compile


def _model():
    """Build a small Nemotron-H with Mamba, MLP and attention layers."""
    args = nemotron_h.ModelArgs(
        model_type="nemotron_h",
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=4,
        attention_bias=False,
        mamba_num_heads=8,
        mamba_head_dim=16,
        mamba_proj_bias=False,
        ssm_state_size=32,
        conv_kernel=4,
        n_groups=2,
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        use_bias=False,
        use_conv_bias=True,
        hybrid_override_pattern=["M", "-", "*", "-", "M", "*"],
    )
    mx.random.seed(0)
    model = nemotron_h.Model(args)
    mx.eval(model.parameters())
    return model


def _decode(model, prompt, tokens):
    """Run the prompt, then one call per token; return the logits and the cache."""
    cache = model.make_cache()
    model(prompt[None], cache=cache)
    mx.eval([entry.state for entry in cache])
    logits = []
    for token in tokens:
        logits.append(model(mx.array([[token]]), cache=cache))
        mx.eval(logits[-1])
    return logits, cache


def run():
    """Compare compiled and eager logits over two generations."""
    prompt = mx.array(list(range(3, 15)))
    tokens = [(5 * i + 1) % 97 for i in range(40)]
    expected, _ = _decode(_model(), prompt, tokens)

    # Capacity 32 holds the 12 prompt positions and 20 compiled tokens; the
    # remaining 20 tokens must fall back to eager decode and still match.
    model = _model()
    enable_model_compile(model, capacity=32)
    for _ in range(2):  # a second generation gets a fresh cache and a fresh trace
        got, cache = _decode(model, prompt, tokens)
        for index, (want, have) in enumerate(zip(expected, got)):
            if not mx.allclose(want, have, rtol=1e-4, atol=1e-4).item():
                raise AssertionError(f"token {index}: compiled decode diverged")
        offsets = {entry.offset for entry in cache if hasattr(entry, "offset")}
        assert offsets == {len(prompt) + len(tokens)}, offsets

    print("whole-model compiled decode: PASS")


if __name__ == "__main__":
    run()
