"""Offline check of the GSM8K evaluator: python3 tests/test_evaluate.py."""

from types import SimpleNamespace

from lm_eval.tasks import TaskManager

from nvfp4_stream import evaluate


def run():
    """Check the task set and one answer generated through a stand-in model."""
    # The task comes from this repository, not from lm-eval's own gsm8k.
    manager = TaskManager(include_path=str(evaluate.TASKS), include_defaults=False)
    assert manager.all_tasks == ["gsm8k", "math_word_problems"], manager.all_tasks

    pieces = ["18 eggs\n", "#### 18", "<|im_end|>", "never reached"]
    seen = []

    def fake_stream(model, tokenizer, prompt, **kwargs):
        """Yield the pieces in place of MLX-LM's stream_generate."""
        seen.append(kwargs)
        for count, piece in enumerate(pieces, 1):
            yield SimpleNamespace(
                text=piece,
                prompt_tokens=len(prompt),
                generation_tokens=count,
                prompt_tps=1.0,
                generation_tps=1.0,
                peak_memory=0.0,
            )

    evaluate.stream_generate = fake_stream
    tokenizer = SimpleNamespace(
        chat_template="x", has_thinking=False, encode=lambda text, **_: [1, 2, 3]
    )
    lm = evaluate.AdapterLM(None, tokenizer, max_tokens=512, prefill_chunk=3)
    request = SimpleNamespace(args=("Question", {"until": ["</s>", "<|im_end|>"]}))
    assert lm.generate_until([request]) == ["18 eggs\n#### 18"]
    assert (lm.prompt_tokens, lm.generated_tokens) == (3, 3)
    assert seen[0]["max_tokens"] == 512 and seen[0]["prefill_step_size"] == 3


if __name__ == "__main__":
    run()
    print("evaluate ok")
