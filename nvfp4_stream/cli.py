# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""The nvfp4-stream command: check a checkpoint, generate, report statistics."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from .index import ModelOptIndex
from .runtime import expert_plan, routed_mlp


def default_model_file(model_name: str) -> Path | None:
    """Return the model file that model_files.json names for this model.

    model_files.json, next to this module, maps a regular expression to a
    model file. The first expression found in the model's directory name
    wins. A relative path is taken from the directory that holds this package.
    """
    package = Path(__file__).parent
    defaults = json.loads((package / "model_files.json").read_text())
    for pattern, path in defaults.items():
        if re.search(pattern, model_name):
            return package.parent / Path(path).expanduser()
    return None


def bolt_model_file(
    index: ModelOptIndex,
    model_dir: Path,
    model_file: Path | None,
    trust_remote_code: bool = False,
) -> Path | None:
    """Resolve the model file Nemotron 3.5 Bolt is imported from.

    Any other checkpoint needs none: ``model_file`` is returned as it is.
    """
    if not index.bolt:
        return model_file
    if model_file is None:
        model_file = default_model_file(model_dir.name)
    if model_file is None and "model_file" in index.config:
        # A directory laid out for mlx-vlm names the file itself. Importing
        # it then follows from the checkpoint, not from the command line.
        if not trust_remote_code:
            raise SystemExit(
                "this checkpoint names a model file to import: pass "
                "--trust-remote-code or --model-file"
            )
        model_file = model_dir / index.config["model_file"]
    if model_file is None:
        raise SystemExit(
            "Nemotron 3.5 Bolt needs --model-file <path to nemotron_bolt.py>"
        )
    return model_file


def add_model_options(
    parser: argparse.ArgumentParser, max_tokens: int, resident_chunk: int
) -> None:
    """Add the options nvfp4-stream and nvfp4-eval share."""
    parser.add_argument(
        "--model",
        metavar="DIR",
        required=True,
        help="local Hugging Face checkpoint directory",
    )
    parser.add_argument(
        "--max-tokens",
        metavar="N",
        type=int,
        default=4096,
        help="most tokens to generate per answer (default: 4096)",
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--no-think asks the chat template for an answer without thinking",
    )
    parser.add_argument(
        "--chat-template-args",
        metavar="JSON",
        type=json.loads,
        default={},
        help="other arguments for the chat template, as a JSON object (see OPTIONS.md)",
    )
    parser.add_argument(
        "--prefill-chunk",
        metavar="N",
        type=int,
        help=f"prompt tokens processed at once (default: {resident_chunk} with "
        "all experts in memory, else what one layer's expert cache holds)",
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
        "--expert-budget-gib",
        metavar="GIB",
        type=float,
        default=8.0,
        help="memory for the expert cache in stream mode (default: 8)",
    )
    parser.add_argument(
        "--workers",
        metavar="N",
        type=int,
        default=6,
        help="threads that read experts (default: 6)",
    )
    parser.add_argument(
        "--device",
        choices=("metal", "cpu"),
        default="metal",
        help="MLX device (default: metal)",
    )
    parser.add_argument(
        "--mlx-cache-gib",
        metavar="GIB",
        type=float,
        default=0.5,
        help="limit of MLX's buffer cache (default: 0.5)",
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
    parser.add_argument(
        "--compile", action="store_true", help="compile NVFP4 expert compute with MLX"
    )
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="let the tokenizer run code from the checkpoint, and import "
        "the model file a checkpoint names",
    )
    parser.add_argument(
        "--model-file",
        metavar="FILE",
        type=Path,
        help="Nemotron 3.5 Bolt: path to txgsync's nemotron_bolt.py "
        "(default: the file model_files.json names for the model)",
    )


def _parser() -> argparse.ArgumentParser:
    """Build the nvfp4-stream command line."""
    parser = argparse.ArgumentParser(
        description="Run a Nemotron ModelOpt (or other supported) checkpoint on MLX"
    )
    add_model_options(parser, max_tokens=1, resident_chunk=2048)
    parser.add_argument(
        "--prompt",
        metavar="TEXT",
        default="Hello",
        help="one user message (default: Hello)",
    )
    parser.add_argument(
        "--output", metavar="FILE", type=Path, help="write generated text to this file"
    )
    parser.add_argument(
        "--stats-output", metavar="FILE", type=Path, help="write run metrics as JSON"
    )
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="print the run summary and per-run statistics as JSON",
    )
    parser.add_argument(
        "--speed",
        action="store_true",
        help="print prompt and generation tok/sec on one line after the text",
    )
    parser.add_argument(
        "--expert-stats",
        action="store_true",
        help="report per-run expert-cache statistics",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="let the tokenizer run code from the checkpoint",
    )


def compile_experts(args, index: ModelOptIndex, expert_mode: str) -> bool:
    """Check --compile-model and return whether --compile applies."""
    if args.compile_model and (
        not index.family.compile_model or expert_mode != "resident"
    ):
        raise SystemExit(
            "--compile-model needs a Nemotron-H checkpoint in resident expert mode"
        )
    # A compiled decode step already contains the expert computation.
    return args.compile and bool(index.moe_layers) and not args.compile_model


def enable_compile(args, index: ModelOptIndex, model, pools, positions: int) -> None:
    """Compile what --compile or --compile-model asks for on a loaded model.

    ``positions`` is the prompt plus the generated tokens the compiled decode
    step holds before its attention buffers grow.
    """
    import mlx.core as mx

    if args.compile_model:
        from .compile_model import enable_model_compile

        enable_model_compile(model, capacity=-(-positions // 64) * 64)
    elif args.compile:
        for layer, pool in pools.items():
            expert = routed_mlp(index, model, layer).switch_mlp
            expert._forward = mx.compile(expert._forward, inputs=pool.tensors)


def speed_line(stats: dict) -> str:
    """Format the prompt and generation speeds of --speed."""
    return (
        f"prompt_tps: {stats['prompt_tps']:.3g} tok/sec; "
        f"generate_tps: {stats['generation_tps']:.3g} tok/sec"
    )


def _parser() -> argparse.ArgumentParser:
    """Build the nvfp4-stream command line."""
    parser = argparse.ArgumentParser(
        description="Run a Nemotron ModelOpt (or other supported) checkpoint on MLX"
    )
    add_model_options(parser, resident_chunk=2048)
    parser.add_argument(
        "--prompt",
        metavar="TEXT",
        default="Hello",
        help="one user message (default: Hello)",
    )
    parser.add_argument(
        "--output", metavar="FILE", type=Path, help="write generated text to this file"
    )
    parser.add_argument(
        "--quiet-inference", action="store_true", help="suppress generated text"
    )
    parser.add_argument(
        "--temp",
        metavar="FLOAT",
        type=float,
        default=0.0,
        help="sampling temperature (default: 0, greedy)",
    )
    parser.add_argument(
        "--top-p",
        metavar="FLOAT",
        type=float,
        default=1.0,
        help="nucleus sampling threshold (default: 1)",
    )
    parser.add_argument(
        "--raw-prompt", action="store_true", help="skip the chat template"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="print the checkpoint summary and exit without loading",
    )
    parser.add_argument(
        "--compile", action="store_true", help="compile NVFP4 expert compute with MLX"
    )
    parser.add_argument(
        "--compile-model",
        action="store_true",
        help="compile the whole one-token decode step (resident experts)",
    )
    parser.add_argument(
        "--runs",
        metavar="N",
        type=int,
        default=1,
        help="generate this many times in one process (default: 1)",
    )
    return parser


def main(argv=None) -> None:
    """Check a local checkpoint, then generate and report run statistics."""
    args = _parser().parse_args(argv)
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")
    if args.prefill_chunk is not None and args.prefill_chunk < 1:
        raise SystemExit("--prefill-chunk must be at least 1")
    model_dir = Path(args.model)
    if not model_dir.is_dir():
        raise SystemExit("--model must be a downloaded local directory")

    try:
        index = ModelOptIndex(model_dir)
        summary = index.expert_summary
        plan = expert_plan(index, args.expert_mode, args.expert_budget_gib)
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(str(error)) from error
    model_file = bolt_model_file(
        index, model_dir, args.model_file, args.trust_remote_code
    )
    expert_mode = plan.mode
    if args.compile_model and expert_mode != "resident":
        raise SystemExit(
            "--compile-model needs resident experts: a compiled step cannot "
            "load streamed experts"
        )
    # A compiled decode step already contains the expert computation.
    compile_experts = args.compile and bool(index.moe_layers) and not args.compile_model
    summary["expert_mode"] = expert_mode
    summary["format"] = index.quant_algo or index.config.get("torch_dtype", "unknown")
    summary["compile"] = compiled_experts
    summary["compile_model"] = args.compile_model
    summary["round_activations"] = args.round_activations
    summary["fp8_kernels"] = args.fp8_kernels
    summary["runs"] = args.runs
    summary["expert_stats"] = args.expert_stats
    summary["source_gib"] = round(index.source_bytes / (1 << 30), 3)
    summary["routed_gib"] = round(summary["routed_bytes"] / (1 << 30), 3)
    summary["slots_per_layer"] = plan.slots
    prefill_chunk = args.prefill_chunk or plan.prefill_chunk
    summary["prefill_chunk"] = prefill_chunk
    if args.verbose or args.check_only:
        print(json.dumps(summary, indent=2))
    if args.check_only:
        return
    if not args.verbose:
        # Read by transformers when it is first imported.
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    from .runtime import aggregate_stats, streaming_model

    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    mx.set_cache_limit(int(args.mlx_cache_gib * (1 << 30)))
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
    ) as (model, tokenizer, pools, reader):
        load_seconds = time.perf_counter() - started
        # With FP8 kernels on, an FP8 tensor the kernel cannot take is expanded
        # to BF16. Report each one.
        dequantized = getattr(index, "fp8_dequantized", [])
        if dequantized:
            print(
                f"FP8 kernels: {len(dequantized)} FP8 tensors expanded to BF16 "
                f"({2 * sum(size for _, size in dequantized) / 1e9:.3f} GB): "
                + ", ".join(name for name, _ in dequantized)
            )
        if compile_experts:
            for layer, pool in pools.items():
                expert = routed_mlp(index, model, layer).switch_mlp
                expert._forward = mx.compile(expert._forward, inputs=pool.tensors)
        prompt = args.prompt
        if not args.raw_prompt and tokenizer.has_chat_template:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_dict=False,
                **args.chat_template_args,
                **({} if args.think else {"enable_thinking": False}),
            )
        prompt_tokens = len(
            tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        )
        enable_compile(
            args, index, model, pools, prompt_tokens + min(args.max_tokens, 1024) + 1
        )
        sampler = make_sampler(temp=args.temp, top_p=args.top_p)
        run_stats = []
        for run in range(1, args.runs + 1):
            if args.expert_stats:
                reader.reset_stats()
                for pool in pools.values():
                    pool.reset_stats()
            run_started = time.perf_counter()
            output = []
            for response in stream_generate(
                model,
                tokenizer,
                prompt,
                max_tokens=args.max_tokens,
                sampler=sampler,
                prefill_step_size=prefill_chunk,
            ):
                output.append(response.text)
                if not args.quiet_inference:
                    print(response.text, end="", flush=True)
            if not args.quiet_inference:
                print()
            if args.output:
                output_path = args.output
                if args.runs > 1:
                    output_path = output_path.with_name(
                        f"{output_path.stem}-run{run}{output_path.suffix}"
                    )
                output_path.write_text("".join(output))
            stats = aggregate_stats(pools, reader, args.expert_stats)
            stats.update(
                run=run,
                compile=compiled_experts,
                compile_model=args.compile_model,
                fp8_dequantized_tensors=len(dequantized),
                fp8_dequantized_gb=2 * sum(size for _, size in dequantized) / 1e9,
                prompt_tokens=response.prompt_tokens,
                prompt_tps=response.prompt_tps,
                generation_tokens=response.generation_tokens,
                generation_tps=response.generation_tps,
                peak_memory_gb=response.peak_memory,
                finish_reason=response.finish_reason,
                load_seconds=load_seconds,
                run_seconds=time.perf_counter() - run_started,
                total_seconds=time.perf_counter() - started,
            )
            run_stats.append(stats)
            if args.speed:
                print(speed_line(stats))
            if args.verbose:
                print(json.dumps(stats, indent=2))
        if args.stats_output:
            args.stats_output.write_text(json.dumps(run_stats, indent=2))


if __name__ == "__main__":
    main()
