# Prefill 与 decode 混合批处理

从 `scheduler.py` 的 `schedule` 看两类 token 如何分享预算，再看 `model_runner.py` 的 `prepare_prefill`。混合轮先为正在生成且无需抢占的请求各选一个 decode token，再把剩余 token 和序列位置分给等待中的 prompt。遇到需要腾 KV 页的情况，原有的抢占路径仍可推进请求。

同一次 forward 的输入顺序是 decode 行在前、prefill 行在后。每个 decode 行的 Q 长度为 1、K 长度是整个历史；每个 prefill 行的 Q 长度为本轮分块长度，K 包含已缓存前缀。两类行共用一次 paged varlen attention 和后续投影。LM head 按 Q 的累积长度取每行的末 token，中间 chunk 的采样值在 postprocess 被丢弃。纯 decode 仍可走 CUDA Graph。

报告里的 `prefill_steps`、`decode_steps` 均包含混合轮，模型前向轮数为二者之和减去 `mixed_steps`。goodput 默认逐请求要求 TTFT ≤ 200 ms，且该请求最慢的生成间隔 ≤ 50 ms，用达标请求数除以整轮秒数。单次 `bench_experiments.py run` 可用 `--ttft-slo-ms` 和 `--itl-slo-ms` 调整阈值。

## 在 AutoDL 上运行

在之前跑通 nano-vLLM 的环境中，从仓库根目录执行。DATA 指向上次回放的 JSONL；如果原文件已丢失，可按相同 seed 重建。若已有数据放在别处，请修改 DATA。

```bash
git fetch origin
git switch codex/experiment-mixed-batching
export MODEL=/root/autodl-tmp/models/Qwen3-0.6B
export DATA=/root/autodl-tmp/nanovllm-mixed-160.jsonl
test -f "$DATA" || python bench_experiments.py make-data "$DATA" --count 160 --seed 42
python -m unittest -v test_mixed_batching
python bench_branch.py --model "$MODEL" --dataset "$DATA" --seeds 42 --rates 8 --output-dir results/mixed-smoke
python bench_branch.py --model "$MODEL" --dataset "$DATA" --output-dir results/mixed-full
```

正式对照使用三个 seed。每项在当前分支内切换实现开关，同种子、同数据运行，默认 128 个 KV 块、每轮预算 1024 tokens。输出包括逐轮 JSON 和 comparison.md，表中同时提供毫秒、总秒数、tok/s 和配对变化率。检查 JSON 的 dataset_sha256 可和上次实验对齐。

默认扫描 4、8、16 req/s 和离线突发。用 `--eager --output-dir results/mixed-eager` 再做一轮，比较两种策略在相同 eager 模式下的结果。检查 `mixed_steps > 0` 才能判断混合路径是否被测到。测试中的固定 token 由测试 sampler 提供，以便对比逐请求逐步 logits，benchmark 仍使用模型的正常采样器。若需和先前交替策略比较，可在旧 chunk-prefill 分支对同一数据、同一到达率重复回放。
