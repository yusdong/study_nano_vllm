# Decode 元数据复用

先读 `nanovllm/engine/model_runner.py` 的 `run`，再读 `decode_metadata.py` 的 `prepare`。每轮 decode 把 token、position、context 长度、KV slot 和温度填入可复用的 pinned 缓冲区。图输入直接更新到捕获时的设备地址，采样完成后才开始下一轮，因此可以安全复用同一份 host 存储。

- `baseline` 走原来的逐步建张量和设备端拷贝路径。
- `staged` 复用 host 缓冲，每轮重新上传活跃行的块表。
- `incremental` 只上传发生变化的行，连续脏行合并。请求换行、页表增长和抢占后重新分配都会刷新。测试覆盖这些情况和补齐行的 slot。
- 优化作用于单卡 CUDA Graph decode。纯 prefill、eager 和多卡使用原路径。

读报告时先比较 staged 与 baseline，再比较 incremental 与 staged。JSON 的 `steps`、`uploaded_table_rows` 和 `table_copies` 只统计优化路径，不含预热；`table_copies` 只数块表 H2D。绝对 TPOT 和输出吞吐用于判断这些操作是否影响整模型。

## 在 AutoDL 上运行

在之前跑通 nano-vLLM 的环境中，从仓库根目录执行。DATA 指向上次回放的 JSONL；如果原文件已丢失，可按相同 seed 重建。若已有数据放在别处，请修改 DATA。

```bash
git fetch origin
git switch codex/experiment-decode-metadata
export MODEL=/root/autodl-tmp/models/Qwen3-0.6B
export DATA=/root/autodl-tmp/nanovllm-mixed-160.jsonl
test -f "$DATA" || python bench_experiments.py make-data "$DATA" --count 160 --seed 42
python -m unittest -v test_decode_metadata
python bench_branch.py --model "$MODEL" --dataset "$DATA" --seeds 42 --rates 8 --output-dir results/decode-smoke
python bench_branch.py --model "$MODEL" --dataset "$DATA" --output-dir results/decode-full
```

正式对照使用三个 seed。每项在当前分支内切换实现开关，同种子、同数据运行，默认 128 个 KV 块、每轮预算 1024 tokens。输出包括逐轮 JSON 和 comparison.md，表中同时提供毫秒、总秒数、tok/s 和配对变化率。检查 JSON 的 dataset_sha256 可和上次实验对齐。

若 AutoDL 镜像提供 Nsight Systems，可在仓库根目录采集独立时间线。先用短回放熟悉时间线；profile 的耗时与常规 benchmark 分开保存。

```bash
for mode in baseline incremental; do
  nsys profile --trace=cuda,nvtx -o "decode-$mode" python bench_experiments.py run "$DATA" --model "$MODEL" --output "profile-$mode.json" --rate inf --kv-blocks 128 --max-seqs 8 --decode-metadata "$mode" --nvtx
done
```

在 NVTX 的 prepare_decode / prepare 区间看 CPU 准备和 H2D 提交，再查看 cudaGraphLaunch、Memcpy 和采样回传。用 `--max-seqs 1/8/32` 分别限制 batch 上限。
