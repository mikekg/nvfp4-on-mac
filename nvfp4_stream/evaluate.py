# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""The nvfp4-eval command: score a local checkpoint on GSM8K with lm-eval."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lm_eval
import mlx.core as mx
from lm_eval.api.model import LM
from lm_eval.tasks import TaskManager
from mlx_lm.evaluate import MLXLM, _lstrip, _rstrip_until, chat_template_fn
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from tqdm import tqdm

from .cli import bolt_model_file
from .index import ModelOptIndex
from .runtime import aggregate_stats, expert_plan, streaming_model

TASKS = Path(__file__).parent / "tasks"


class AdapterLM(MLXLM):
    """MLX-LM's lm-eval model, generating through a model the adapter loaded."""

    def __init__(
        self, model, tokenizer, max_tokens: int, prefill_chunk: int, compile=None
    ):
        LM.__init__(self)
        self._model, self.tokenizer = model, tokenizer
        self._max_tokens = max_tokens
        self._batch_size = 1
        self.use_chat_template = tokenizer.chat_template is not None
        self._sampler = make_sampler(temp=0.0)
        self._prefill_chunk = prefill_chunk
        # Called with the longest prompt before the first answer.
        self._compile = compile
        self.prompt_tokens = self.generated_tokens = 0
        self.prompt_seconds = self.generation_seconds = 0.0
        self.peak_memory = 0.0

    def generate_until(self, requests) -> list[str]:
        """Answer each request greedily, stopping at its stop strings."""
        # ponytail: one request at a time; MLX-LM's batch_generate is the
        # upgrade path.
        completions = []
        if self._compile:
            longest = max(
                len(self.tokenizer.encode(request.args[0])) for request in requests
            )
            self._compile(longest + min(self._max_tokens, 1024) + 1)
            self._compile = None
        for context, options in tqdm([request.args for request in requests]):
            prompt = self.tokenizer.encode(
                context, add_special_tokens=not self.use_chat_template
            )
            text, response = "", None
            for response in stream_generate(
                self._model,
                self.tokenizer,
                prompt,
                max_tokens=self._max_tokens,
                sampler=self._sampler,
                prefill_step_size=self._prefill_chunk,
            ):
                text += response.text
                if any(stop in text for stop in options["until"]):
                    break
            if response is not None:
                self.prompt_tokens += response.prompt_tokens
                self.generated_tokens += response.generation_tokens
                self.prompt_seconds += response.prompt_tokens / response.prompt_tps
                self.generation_seconds += (
                    response.generation_tokens / response.generation_tps
                )
                self.peak_memory = max(self.peak_memory, response.peak_memory)
            text = _rstrip_until(text, options["until"])
            if self.tokenizer.has_thinking:
                text = _lstrip(text, self.tokenizer.think_end)
            completions.append(text)
            # Saved as it is produced: a run that stops resumes from here.
            self.cache_hook.add_partial("generate_until", (context, options), text)
        return completions


def _parser() -> argparse.ArgumentParser:
    """Build the nvfp4-eval command line."""
    parser = argparse.ArgumentParser(
        description="Score a local checkpoint on five-shot GSM8K"
    )
    add_model_options(parser, resident_chunk=512)
    parser.add_argument(
        "--limit", metavar="N", type=int, help="score only the first N questions"
    )
    parser.add_argument(
        "--output-dir",
        metavar="DIR",
        type=Path,
        default=Path("eval-results"),
        help="directory for the scores, the answers and the resume file",
    )
    parser.add_argument(
        "--model-file",
        metavar="FILE",
        type=Path,
        help="Nemotron 3.5 Bolt: path to txgsync's nemotron_bolt.py "
        "(default: the file model_files.json names for the model)",
    )
    parser.add_argument(
        "--prefill-chunk",
        metavar="N",
        type=int,
        help="prompt tokens processed at once (default: 512 with all experts "
        "in memory, else what one layer's expert cache holds)",
    )
    # The options of nvfp4-stream.
    parser.add_argument(
        "--mlx-cache-gib",
        metavar="GIB",
        type=float,
        default=0.5,
        help="limit of MLX's buffer cache (default: 0.5)",
    )
    parser.add_argument(
        "--expert-budget-gib",
        metavar="GIB",
        type=float,
        default=8.0,
        help="memory for the expert cache in stream mode (default: 8)",
    )
    parser.add_argument(
        "--expert-mode",
        choices=("auto", "resident", "stream"),
        default="auto",
        help="resident holds every routed expert in memory, stream reads "
        "experts from the checkpoint as the router selects them "
        "(default: auto, resident when the checkpoint fits in memory)",
    )
    parser.add_argument(
        "--round-activations",
        action="store_true",
        help="round activations to NVFP4 before each NVFP4 matmul",
    )
    parser.add_argument(
        "--fp8-kernels",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--no-fp8-kernels expands FP8 weights to BF16 while loading",
    )
    return parser


def main(argv=None) -> None:
    """Load a checkpoint through the adapter and score it on GSM8K."""
    args = _parser().parse_args(argv)
    model_dir = Path(args.model)
    try:
        index = ModelOptIndex(model_dir)
        # ponytail: 512 bounds prompt memory; raise it with --prefill-chunk.
        plan = expert_plan(
            index, args.expert_mode, args.expert_budget_gib, resident_chunk=512
        )
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(str(error)) from error
    expert_mode = plan.mode
    model_file = bolt_model_file(index, model_dir, args.model_file)
    prefill_chunk = args.prefill_chunk or plan.prefill_chunk
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    mx.set_cache_limit(int(args.mlx_cache_gib * (1 << 30)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"gsm8k-{model_dir.name}"
    started = time.perf_counter()
    with streaming_model(
        index,
        expert_budget_gib=args.expert_budget_gib,
        expert_mode=expert_mode,
        workers=args.workers,
        trust_remote_code=args.trust_remote_code,
        expert_stats=args.expert_stats,
        round_activations=args.round_activations,
        fp8_kernels=args.fp8_kernels,
        model_file=model_file,
    ) as (model, tokenizer, _, _):
        lm = AdapterLM(model, tokenizer, args.max_tokens, prefill_chunk)
        AdapterLM.apply_chat_template = chat_template_fn(
            **args.chat_template_args,
            **({} if args.think else {"enable_thinking": False}),
        )
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=["gsm8k"],
            task_manager=TaskManager(include_path=str(TASKS), include_defaults=False),
            apply_chat_template=lm.use_chat_template,
            limit=args.limit,
            # Answers already in this file are not generated again.
            use_cache=str(args.output_dir / f"{stem}-answers"),
        )
        # The statistics of nvfp4-stream, over every question answered.
        stats = aggregate_stats(pools, reader, args.expert_stats)
        stats.update(
            compile=compiled_experts,
            compile_model=args.compile_model,
            prompt_tokens=lm.prompt_tokens,
            prompt_tps=lm.prompt_tokens / max(lm.prompt_seconds, 1e-9),
            generation_tokens=lm.generated_tokens,
            generation_tps=lm.generated_tokens / max(lm.generation_seconds, 1e-9),
            peak_memory_gb=lm.peak_memory,
            load_seconds=load_seconds,
            total_seconds=time.perf_counter() - started,
        )
    report = {
        "model": model_dir.name,
        "expert_mode": expert_mode,
        "device": args.device,
        "round_activations": args.round_activations,
        "fp8_kernels": args.fp8_kernels,
        "think": args.think,
        "chat_template_args": args.chat_template_args,
        "max_tokens": args.max_tokens,
        "prefill_chunk": prefill_chunk,
        "results": results["results"]["gsm8k"],
        "stats": stats,
    }
    scores = report["results"]
    print(
        f"GSM8K: strict {100 * scores['exact_match,strict-match']:.2f}%, "
        f"flexible {100 * scores['exact_match,flexible-extract']:.2f}%"
    )
    if args.speed:
        print(speed_line(stats))
    if args.verbose:
        print(json.dumps(report, indent=2))
    if args.stats_output:
        args.stats_output.write_text(json.dumps(stats, indent=2))
    (args.output_dir / f"{stem}.json").write_text(json.dumps(report, indent=2))
    (args.output_dir / f"{stem}-samples.json").write_text(
        json.dumps(results["samples"]["gsm8k"], indent=2, default=str)
    )


if __name__ == "__main__":
    main()
