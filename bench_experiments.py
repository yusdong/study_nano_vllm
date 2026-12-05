"""Replay one synthetic mixed workload across nano-vLLM experiment branches."""

import argparse
from functools import wraps
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess

from bench_latency import Request, build_arrival_times, run_benchmark


def write_dataset(path, count, seed):
    rng = random.Random(seed)

    def tokens(length):
        return [rng.randrange(10001) for _ in range(length)]

    prefixes = [tokens(1024) for _ in range(4)]
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for i in range(count):
            kind = ("short", "long", "shared", "short")[i % 4]
            if kind == "shared":
                prompt = prefixes[(i // 4) % 4] + tokens(rng.randint(64, 192))
            else:
                length = rng.randint(64, 192) if kind == "short" else rng.randint(2304, 3072)
                prompt = tokens(length)
            row = dict(kind=kind, prompt_token_ids=prompt, max_tokens=rng.randint(64, 128))
            print(json.dumps(row, separators=(",", ":")), file=stream)


def replay(args):
    import torch
    from nanovllm import LLM, SamplingParams
    from nanovllm.outputs import BenchmarkStats

    data = args.dataset.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if not rows:
        raise ValueError("Dataset is empty")
    requests = [
        Request(row["prompt_token_ids"], SamplingParams(max_tokens=row["max_tokens"], ignore_eos=True))
        for row in rows
    ]
    arrivals = build_arrival_times(len(rows), args.rate, args.seed)
    torch.manual_seed(args.seed)
    model = args.model.expanduser().resolve()
    llm = LLM(
        str(model),
        max_num_batched_tokens=args.batch_tokens,
        max_num_seqs=args.max_seqs,
        max_model_len=4096,
        max_kvcache_blocks=args.kv_blocks,
        enforce_eager=args.eager,
        enable_chunked_prefill=not args.no_chunk_prefill,
        enable_prefix_cache=not args.no_prefix_cache,
        decode_metadata_mode=args.decode_metadata,
    )
    config = llm.model_runner.config
    if args.nvtx:
        # 只在采集时间线时加标记；常规对照不承担 profiler 的 Python 开销。
        runner = llm.model_runner
        def mark(owner, name):
            original = getattr(owner, name)
            @wraps(original)
            def measured(*a, **kw):
                with torch.cuda.nvtx.range(name):
                    return original(*a, **kw)
            setattr(owner, name, measured)
        mark(runner, "prepare_decode")
        mark(runner, "run_model")
        mark(runner.sampler, "forward")
        if runner.decode_metadata is not None:
            mark(runner.decode_metadata, "prepare")
    if args.kv_blocks is not None and config.num_kvcache_blocks != args.kv_blocks:
        raise ValueError(f"Requested {args.kv_blocks} KV blocks, available {config.num_kvcache_blocks}")
    capacity = min(config.max_model_len, config.num_kvcache_blocks * config.kvcache_block_size)
    for request in requests:
        ids = request.prompt_token_ids
        if (not ids or min(ids) < 0 or max(ids) >= config.hf_config.vocab_size
                or request.sampling_params.max_tokens < 1
                or len(ids) + request.sampling_params.max_tokens > capacity):
            raise ValueError("Invalid prompt or output length for model vocabulary and KV capacity")

    llm.generate([[0] * 64], SamplingParams(max_tokens=8, ignore_eos=True), use_tqdm=False)
    scheduler = llm.scheduler
    counters = {
        "prefill_tokens": llm,
        "prefill_steps": llm,
        "partial_prefill_steps": llm,
        "decode_steps": llm,
        "prefix_query_tokens": scheduler,
        "prefix_hit_tokens": scheduler,
    }
    before = {key: getattr(owner, key) for key, owner in counters.items()}
    metadata = llm.model_runner.decode_metadata
    if metadata is not None:
        for name in ("steps", "uploaded_table_rows", "table_copies"):
            counters[name] = metadata
            before[name] = getattr(metadata, name)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    finished, duration = run_benchmark(llm, requests, arrivals, use_tqdm=False)
    if len(finished) != len(rows):
        raise RuntimeError("Some requests did not finish")
    metrics = [finished[key].metrics for key in sorted(finished)]
    for row, metric in zip(rows, metrics):
        if row["max_tokens"] != metric.num_completion_tokens:
            raise RuntimeError("Unexpected completion length")

    stats = BenchmarkStats.from_metrics(metrics, duration)
    measured = {key: getattr(owner, key) - before[key] for key, owner in counters.items()}
    queries, hits = measured["prefix_query_tokens"], measured["prefix_hit_tokens"]
    by_kind = {
        kind: BenchmarkStats.from_metrics(
            [m for row, m in zip(rows, metrics) if row["kind"] == kind], duration,
        ).to_dict()
        for kind in sorted({row["kind"] for row in rows})
    }
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
        capture_output=True, text=True,
    ).stdout.strip()
    report = {
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "commit": commit,
        "scenario": args.scenario,
        "variant": args.variant,
        "config": {
            "model": str(model),
            "seed": args.seed,
            "rate": args.rate if args.rate != float("inf") else "inf",
            "batch_tokens": args.batch_tokens,
            "max_num_seqs": config.max_num_seqs,
            "max_model_len": config.max_model_len,
            "kv_block_size": config.kvcache_block_size,
        },
        "eager": args.eager,
        "chunked_prefill": config.enable_chunked_prefill,
        "decode_metadata_mode": config.decode_metadata_mode,
        "prefix_cache": config.enable_prefix_cache,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "kv_blocks": config.num_kvcache_blocks,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved(),
        **measured,
        "prefix_token_hit_rate": hits / queries if queries else None,
        "stats": stats.to_dict(),
        "by_kind": by_kind,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(stats.summary())


def compare(paths):
    pairs = defaultdict(dict)
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        key = (report["scenario"], report["config"]["seed"])
        variant = report["variant"]
        if variant in pairs[key]:
            raise ValueError(f"Duplicate result for {key}, {variant}")
        pairs[key][variant] = report

    def measurements(report):
        stats = report["stats"]
        kinds = report["by_kind"]

        def p90_ttft(kind):
            return kinds[kind]["ttft_ms"]["p90"] if kind in kinds else None

        return (
            stats["ttft_ms"]["p90"],
            stats["itl_ms"]["p99"] if stats["itl_ms"] else None,
            stats["tpot_ms"]["p90"] if stats["tpot_ms"] else None,
            p90_ttft("long"), p90_ttft("shared"),
            stats["output_token_throughput"], report["prefix_token_hit_rate"],
            stats["num_preemptions"], report["peak_torch_allocated_bytes"],
        )

    deltas = defaultdict(list)
    matching_fields = ("dataset_sha256", "config", "gpu", "torch", "cuda", "kv_blocks")
    for (scenario, seed), reports in sorted(pairs.items()):
        if "baseline" not in reports:
            raise ValueError(f"Missing baseline for {scenario}, seed {seed}")
        baseline = reports["baseline"]
        reference = measurements(baseline)
        for variant, report in sorted(reports.items()):
            if variant == "baseline":
                continue
            for field in matching_fields:
                if report[field] != baseline[field]:
                    raise ValueError(f"Mismatched {field} for {scenario}, seed {seed}, {variant}")
            changes = []
            for i, (old, new) in enumerate(zip(reference, measurements(report))):
                if old is None or new is None:
                    changes.append(None)
                elif i == 6:
                    changes.append((new - old) * 100)
                elif i == 7:
                    changes.append(new - old)
                else:
                    changes.append((new / old - 1) * 100 if old else None)
            deltas[scenario, variant].append(changes)
    if not deltas:
        raise ValueError("Provide at least one variant with a matching baseline")

    print("| Scenario | Variant | Pairs | P90 TTFT % | P99 ITL % | P90 TPOT % | Long TTFT % |"
          " Shared TTFT % | Output tok/s % | Prefix hit pp | Preemptions | Peak allocated % |")
    print("|" + " --- |" * 12)
    for (scenario, variant), repeats in sorted(deltas.items()):
        cells = []
        for column in zip(*repeats):
            samples = [value for value in column if value is not None]
            cells.append(f"{median(samples):+.2f}" if samples else "—")
        print("| " + " | ".join([scenario, variant, str(len(repeats)), *cells]) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("make-data")
    generate.add_argument("dataset", type=Path)
    generate.add_argument("--count", type=int, default=160)
    generate.add_argument("--seed", type=int, default=42)
    run = commands.add_parser("run")
    run.add_argument("dataset", type=Path)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--rate", type=float, default=8)
    run.add_argument("--batch-tokens", type=int, default=1024)
    run.add_argument("--kv-blocks", type=int)
    run.add_argument("--eager", action="store_true")
    run.add_argument("--no-chunk-prefill", action="store_true")
    run.add_argument("--decode-metadata", choices=["baseline", "staged", "incremental"], default="incremental")
    run.add_argument("--nvtx", action="store_true")
    run.add_argument("--max-seqs", type=int, default=32, choices=[1, 8, 32])
    run.add_argument("--no-prefix-cache", action="store_true")
    run.add_argument("--scenario", default="online")
    run.add_argument("--variant", default="baseline")
    summary = commands.add_parser("compare")
    summary.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "make-data":
        if args.count < 1:
            parser.error("--count must be positive")
        write_dataset(args.dataset, args.count, args.seed)
    elif args.command == "run":
        if not args.rate > 0 or args.batch_tokens < 1 or (args.kv_blocks is not None and args.kv_blocks < 1):
            parser.error("rate, token budget, and KV capacity must be positive")
        replay(args)
    else:
        try:
            compare(args.reports)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
