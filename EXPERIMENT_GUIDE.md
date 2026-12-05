# Triton 融合 Q/K RMSNorm、RoPE 与 KV 写入

建议按 `models/qwen3.py` → `layers/fused_decode.py` → `layers/attention.py` 阅读。每个 Triton program 负责一个 token 的一个 Q 或 KV head。在寄存器里完成 RMSNorm 和半向量旋转，Q 写给 attention，K 和 V 写入 slot 对应的分页缓存。Q 与 KV 的 head 数可不同，slot=-1 的 graph 补齐行跳过缓存写入。

当前适用范围为无 QKV bias 且有 Q/K RMSNorm 的 Qwen3 decode，FP16/BF16，head_dim 为 32、64、128 或 256。prefill 和不适配的配置走原实现。测试用相同输入对照已有 torch.compile RMSNorm、RoPE 和 store_kvcache，覆盖两种 dtype、全部支持的 head_dim、分页和补齐行。

## 在 AutoDL 上运行

在之前跑通 nano-vLLM 的环境中，从仓库根目录执行。DATA 指向上次回放的 JSONL；如果原文件已丢失，可按相同 seed 重建。若已有数据放在别处，请修改 DATA。

```bash
git fetch origin
git switch codex/experiment-fused-qk-rope-kv
export MODEL=/root/autodl-tmp/models/Qwen3-0.6B
export DATA=/root/autodl-tmp/nanovllm-mixed-160.jsonl
test -f "$DATA" || python bench_experiments.py make-data "$DATA" --count 160 --seed 42
python -m unittest -v test_fused_decode
python bench_branch.py --model "$MODEL" --dataset "$DATA" --seeds 42 --rates 8 --output-dir results/fused-smoke
python bench_branch.py --model "$MODEL" --dataset "$DATA" --output-dir results/fused-full
```

正式对照使用三个 seed。每项在当前分支内切换实现开关，同种子、同数据运行，默认 128 个 KV 块、每轮预算 1024 tokens。输出包括逐轮 JSON 和 comparison.md，表中同时提供毫秒、总秒数、tok/s 和配对变化率。检查 JSON 的 dataset_sha256 可和上次实验对齐。

检查 GPU 报告的 `fused_decode_layers`，它是实际配置为融合 decode 的模型层数。运行 `python test_fused_decode.py --bench` 查看 batch 1、8、32 下基线与融合算子的稳态中位耗时（µs）。该微基准只覆盖 RMSNorm、RoPE 和 KV 写入；整模型用 bench_branch 的 TPOT、ITL 和输出 tok/s 评估。首次运行会编译两条路径。
