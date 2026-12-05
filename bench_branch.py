"""用同一份 JSONL 做逐 seed 对照。运行 python bench_branch.py --help 查看参数。"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys


CASES = {"baseline": ["--decode-metadata", "baseline"], "staged": ["--decode-metadata", "staged"],
         "incremental": ["--decode-metadata", "incremental"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--rates", nargs="+", type=float, default=[8.0, math.inf])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--kv-blocks", type=int, default=128)
    args = parser.parse_args()
    if not args.dataset.is_file():
        parser.error("找不到 JSONL；请先用 make-data 生成，或传入上次实验的数据文件")
    if not all(rate > 0 for rate in args.rates):
        parser.error("请求率必须为正数或 inf")
    root = Path(__file__).resolve().parent
    driver = [sys.executable, str(root / "bench_experiments.py")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_paths = []
    lines = ["| req/s | seed | 方案 | P90 TTFT (ms) | P99 ITL (ms) | P90 TPOT (ms) | 耗时 (s) | 输出 tok/s | 页表 H2D 次数（优化路径） |",
             "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for rate in args.rates:
        for seed in args.seeds:
            for variant, switches in CASES.items():
                # 每组都是新进程，CUDA Graph、KV 池和计数器从相同的初始状态开始。
                scenario = f"{'eager' if args.eager else 'graph'}-rate-{rate:g}"
                path = args.output_dir / f"{scenario}-{seed}-{variant}.json"
                command = driver + ["run", str(args.dataset), "--model", str(args.model),
                                    "--output", str(path), "--scenario", scenario, "--variant", variant,
                                    "--rate", str(rate), "--seed", str(seed), "--kv-blocks", str(args.kv_blocks)]
                subprocess.run(command + (["--eager"] if args.eager else []) + switches, check=True)
                report_paths.append(str(path))
                report = json.loads(path.read_text(encoding="utf-8"))
                stats = report["stats"]
                def latency(metric, percentile):
                    values = stats[metric]
                    return f"{values[percentile]:.2f}" if values else "—"
                line = (f"| {rate:g} | {seed} | {variant} | {latency('ttft_ms', 'p90')} | "
                        f"{latency('itl_ms', 'p99')} | {latency('tpot_ms', 'p90')} | "
                        f"{stats['duration_ms']/1000:.3f} | {stats['output_token_throughput']:.2f} |")
                line += f" {report.get('table_copies', '—')} |"
                lines.append(line)
    # 前表保留每轮绝对耗时，后表复用已有工具校验输入一致性并计算配对变化率。
    delta = subprocess.check_output(driver + ["compare", *report_paths], text=True, encoding="utf-8")
    output = args.output_dir / "comparison.md"
    output.write_text("\n".join(lines) + "\n\n" + delta, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
