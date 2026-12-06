"""Latency benchmark (TTFT / TPOT / ITL / E2E) for nano-vllm.

The default synthetic dataset mirrors ``bench.py`` exactly:

* ``num_seqs`` requests
* prompt token ids ~ randint(0, 10000), length ~ randint(min_input_len, max_input_len)
* output length ~ randint(min_output_len, max_output_len), ``ignore_eos=True``
* seed=0 reproduces the same 133,966 total output tokens as ``bench.py``

Two arrival modes:

* ``--request-rate inf`` (default): all requests are submitted at t=0,
  i.e. the same offline batched setting as ``bench.py``. TTFT here includes
  queueing delay of requests that wait for earlier prefills.
* ``--request-rate R``: online serving simulation where requests arrive
  following a Poisson process with mean rate R (req/s), mirroring vLLM's
  ``benchmark_serving.py``.

Examples:

    # offline batch benchmark, same dataset as bench.py
    python bench_latency.py

    # online benchmark, Poisson arrivals at 4 req/s
    python bench_latency.py --request-rate 4

    # fixed-length requests, results dumped to json
    python bench_latency.py --min-input-len 512 --max-input-len 512 \
        --min-output-len 256 --max-output-len 256 --output-json result.json
"""

import argparse
import json
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nanovllm import SamplingParams
    from nanovllm.outputs import StepOutput


@dataclass(slots=True)
class Request:
    prompt_token_ids: list[int]
    sampling_params: "SamplingParams"


def build_random_dataset(
    num_seqs: int,
    min_input_len: int,
    max_input_len: int,
    min_output_len: int,
    max_output_len: int,
    temperature: float,
    ignore_eos: bool,
    seed: int,
) -> list[Request]:
    """Random synthetic dataset, generated exactly like ``bench.py``.

    The rng call order is identical to ``bench.py`` (prompt ids first, then
    max_tokens), so the default arguments yield the same workload (and the
    same 133,966 output tokens) as ``bench.py`` with ``seed(0)``.
    """
    from nanovllm import SamplingParams

    rng = random.Random(seed)
    prompt_token_ids = [
        [rng.randint(0, 10000) for _ in range(rng.randint(min_input_len, max_input_len))]
        for _ in range(num_seqs)
    ]
    sampling_params = [
        SamplingParams(
            temperature=temperature,
            ignore_eos=ignore_eos,
            max_tokens=rng.randint(min_output_len, max_output_len),
        )
        for _ in range(num_seqs)
    ]
    return [Request(ids, sp) for ids, sp in zip(prompt_token_ids, sampling_params)]


def build_arrival_times(num_seqs: int, request_rate: float, seed: int) -> list[float]:
    """Arrival times (seconds, relative to the benchmark start).

    ``inf`` rate means all requests arrive at t=0 (offline batch); otherwise
    the inter-arrival times are exponentially distributed (Poisson process).
    """
    if math.isinf(request_rate):
        return [0.0] * num_seqs
    rng = random.Random(seed)
    arrival_times = [0.0]
    for _ in range(num_seqs - 1):
        arrival_times.append(arrival_times[-1] + rng.expovariate(request_rate))
    return arrival_times


def run_benchmark(
    llm,
    requests: "list[Request]",
    arrival_times: "list[float]",
    use_tqdm: bool = True,
) -> "tuple[dict[int, StepOutput], float]":
    """Drive the engine with a custom serving loop and collect finished requests.

    Returns (finished outputs keyed by request id, total duration in seconds).
    """
    assert len(requests) == len(arrival_times)
    from tqdm.auto import tqdm

    pending = deque(zip(arrival_times, requests))
    arrivals_by_id = {}
    finished: "dict[int, StepOutput]" = {}
    prefill_throughput = decode_throughput = 0.0
    pbar = tqdm(total=len(requests), desc="Benchmarking", dynamic_ncols=True, disable=not use_tqdm)
    start = perf_counter()
    while pending or not llm.is_finished():
        now = perf_counter() - start
        while pending and pending[0][0] <= now:
            arrival, request = pending.popleft()
            request_id = llm.add_request(request.prompt_token_ids, request.sampling_params)
            arrivals_by_id[request_id] = start + arrival
        if llm.is_finished():
            # engine idle: no running seq and the next request has not arrived yet
            time.sleep(max(0, start + pending[0][0] - perf_counter()))
            continue
        t = perf_counter() if use_tqdm else None
        outputs, num_tokens = llm.step()
        if t is not None:
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
        for output in outputs:
            if output.finished:
                output.metrics.arrival_time = arrivals_by_id[output.request_id]
                finished[output.request_id] = output
                pbar.update(1)
    duration = perf_counter() - start
    pbar.close()
    return finished, duration


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", type=str, default="~/huggingface/Qwen3-0.6B/", help="model path")
    parser.add_argument("--num-seqs", type=int, default=256, help="number of requests")
    parser.add_argument("--min-input-len", type=int, default=100, help="min prompt length (tokens)")
    parser.add_argument("--max-input-len", type=int, default=1024, help="max prompt length (tokens)")
    parser.add_argument("--min-output-len", type=int, default=100, help="min output length (tokens)")
    parser.add_argument("--max-output-len", type=int, default=1024, help="max output length (tokens)")
    parser.add_argument("--temperature", type=float, default=0.6, help="sampling temperature")
    parser.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True,
                        help="ignore eos so output length == sampled max_tokens (recommended for random prompts)")
    parser.add_argument("--request-rate", type=float, default=float("inf"),
                        help="mean arrival rate in req/s (Poisson process); inf = offline batch (all at t=0)")
    parser.add_argument("--seed", type=int, default=0, help="dataset / arrival seed")
    # engine options
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=512)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    # misc
    parser.add_argument("--output-json", type=str, default=None, help="dump summary + per-request results to this file")
    parser.add_argument("--no-tqdm", action="store_true", help="disable the progress bar")
    args = parser.parse_args()
    if args.min_input_len > args.max_input_len or args.min_output_len > args.max_output_len:
        parser.error("min length must not exceed max length")
    if args.max_input_len + args.max_output_len > args.max_model_len:
        parser.error(f"max_input_len + max_output_len ({args.max_input_len + args.max_output_len}) exceeds max_model_len ({args.max_model_len})")
    args.model = os.path.expanduser(args.model)
    return args


def main():
    args = parse_args()
    from nanovllm import LLM, SamplingParams
    from nanovllm.outputs import BenchmarkStats

    requests = build_random_dataset(
        num_seqs=args.num_seqs,
        min_input_len=args.min_input_len,
        max_input_len=args.max_input_len,
        min_output_len=args.min_output_len,
        max_output_len=args.max_output_len,
        temperature=args.temperature,
        ignore_eos=args.ignore_eos,
        seed=args.seed,
    )
    arrival_times = build_arrival_times(args.num_seqs, args.request_rate, args.seed)

    rate = "inf (offline batch)" if math.isinf(args.request_rate) else f"{args.request_rate:g} req/s (Poisson)"
    print(f"model: {args.model}")
    print(f"num_seqs: {args.num_seqs}, input_len: U[{args.min_input_len}, {args.max_input_len}], "
          f"output_len: U[{args.min_output_len}, {args.max_output_len}], request_rate: {rate}, seed: {args.seed}")

    llm = LLM(
        args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        enforce_eager=args.enforce_eager,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    # warmup, same as bench.py
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)

    finished, duration = run_benchmark(llm, requests, arrival_times, use_tqdm=not args.no_tqdm)
    assert len(finished) == args.num_seqs, f"{args.num_seqs - len(finished)} requests did not finish"

    metrics = [output.metrics for output in finished.values()]
    stats = BenchmarkStats.from_metrics(metrics, duration)
    print(stats.summary())

    if args.output_json:
        def request_entry(request_id: int) -> dict:
            m = finished[request_id].metrics
            return {
                "request_id": request_id,
                "num_prompt_tokens": m.num_prompt_tokens,
                "num_output_tokens": m.num_completion_tokens,
                "ttft_ms": round(m.ttft * 1000, 3),
                "tpot_ms": round(m.tpot * 1000, 3) if m.tpot is not None else None,
                "e2e_latency_ms": round(m.e2e_latency * 1000, 3),
                "queue_time_ms": round(m.queue_time * 1000, 3) if m.queue_time is not None else None,
                "num_preemptions": m.num_preemptions,
            }

        payload = {
            "config": {
                k: ("inf" if isinstance(v, float) and math.isinf(v) else v)
                for k, v in vars(args).items()
            },
            "stats": stats.to_dict(),
            "requests": [request_entry(request_id) for request_id in sorted(finished)],
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Results saved to {args.output_json}")


if __name__ == "__main__":
    main()
