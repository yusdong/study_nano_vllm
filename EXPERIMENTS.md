# nano-vLLM AutoDL 对照实验

当前版本已支持 chunked prefill、paged KV cache 和基于哈希的整块前缀复用。实验以 `codex/experiment-baseline` 为参照，各优化分支可单独测量。默认 KV 块大小是 256 tokens，每次实验使用单卡。

## 改动与观测指标

| 分支或配置 | 改动 | 优先比较 |
| --- | --- | --- |
| `codex/experiment-baseline` | 沿用 prefill 优先的调度和 FIFO 空闲 KV 块。提供统一 benchmark、KV 容量限制及分块和缓存统计 | 各场景参照 |
| `codex/experiment-chunk-prefill` | 若仍有 prefill 等待，上轮 prefill 后先尝试一轮无需抢占的 decode，然后再给 prefill 机会。prefill 和 decode 各自执行独立批次 | P99 ITL、P90 TPOT、长请求 P90 TTFT、输出吞吐 |
| `codex/experiment-kv-retention` | 优先回收当前不可命中的空闲 KV 块。可命中块按释放顺序淘汰。用 OrderedDict 移除命中块，避免 deque 的线性查找 | 受限 KV 下的命中率、实际 prefill tokens、shared 请求 P90 TTFT |
| `codex/experiment-prefill-head` | 中间 chunk 只跑 transformer 和 KV 写入，省掉输出投影、采样及 token 拷回 CPU。保留一次 GPU 同步，末尾 chunk 和 decode 按原流程采样 | 长请求 P90 TTFT、P99 ITL、输出吞吐。核对确实存在中间 chunk |
| baseline + `--no-chunk-prefill` | 每条请求的剩余输入一次处理。单条超过 batch token 预算时允许单独运行，其他批次仍受预算限制 | 长请求 P90 TTFT、短请求 P99 ITL、峰值显存 |
| baseline + `--no-prefix-cache` | 关闭整块前缀的哈希和复用，保留 paged KV 以及同一请求内跨 chunk 的 KV | shared 请求 P90 TTFT、实际 prefill tokens |
| baseline + `--eager` | 关掉 decode CUDA Graph | P90 TPOT、饱和输出吞吐、峰值显存 |

可从 `nanovllm/engine/scheduler.py` 跟踪两个调度消融和 decode 插队，从 `nanovllm/engine/block_manager.py` 跟踪 KV 策略，从 `nanovllm/engine/model_runner.py` 跟踪中间 chunk 的计算。

## 传到 AutoDL

四条分支位于同一个 nano-vLLM Git 仓库。代码位于仓库根目录的 `nanovllm/`，benchmark 位于根目录。

### 通过 GitHub 同步

在本地 nano-vLLM 仓库执行以下命令，将实验分支推到 `origin`。

```bash
git push -u origin codex/experiment-baseline codex/experiment-chunk-prefill codex/experiment-kv-retention codex/experiment-prefill-head
```

在 AutoDL 上克隆同一个仓库。

```bash
git clone -b codex/experiment-baseline https://github.com/yusdong/study_nano_vllm.git nano-vllm-exp
cd nano-vllm-exp
```

如果已经在 AutoDL 克隆过仓库，进入原目录执行 `git fetch origin`，再执行 `git switch codex/experiment-baseline`。

### 通过 bundle 传输

若 AutoDL 连不上 GitHub，在本地 nano-vLLM 仓库打包这些分支。

```bash
git bundle create nano-vllm-exp.bundle codex/experiment-baseline codex/experiment-chunk-prefill codex/experiment-kv-retention codex/experiment-prefill-head
```

把 `nano-vllm-exp.bundle` 上传到 AutoDL 后，执行以下命令。

```bash
git clone -b codex/experiment-baseline nano-vllm-exp.bundle nano-vllm-exp
cd nano-vllm-exp
```

## 环境和小规模验证

选有兼容 PyTorch、Triton 和 FlashAttention 2 的 Linux CUDA 环境。RTX 3090 和 RTX 4090 都属于 FlashAttention 2 文档列出的架构。实验用同一台机器、同一张卡、同一份本地 Qwen3-0.6B 权重和相同 Python 环境。[FlashAttention 2 CUDA 支持](https://github.com/Dao-AILab/flash-attention#nvidia-cuda-support)

```bash
export CUDA_VISIBLE_DEVICES=0
MODEL=/root/autodl-tmp/Qwen3-0.6B   # 改为实际权重目录
mkdir -p ../results
nvidia-smi > ../results/nvidia-smi.txt
python -m pip freeze > ../results/pip-freeze.txt
python -c 'import torch, triton, flash_attn, transformers, xxhash; assert torch.cuda.is_available()'
python bench_experiments.py make-data ../mixed.jsonl --count 160 --seed 42
python bench_experiments.py make-data ../smoke.jsonl --count 20 --seed 42

for branch in baseline chunk-prefill kv-retention prefill-head; do
  git switch "codex/experiment-$branch" || exit 1
  python bench_experiments.py run ../smoke.jsonl --model "$MODEL" \
    --rate inf --kv-blocks 64 --scenario smoke --variant "$branch" \
    --output "../results/smoke-$branch.json" || exit 1
done
```

## 跑正式实验

先用 baseline 在同一数据上试 `--rate 4/8/16`，观察 `queue_time_ms` 和输出吞吐。选一个有排队、长请求与 decode 有重叠的速率。以下 `RATE=8` 是起跑值。每条命令启动新进程，在同一张卡上顺序跑。正式数据只生成一次。

```bash
set -e
RATE=8
run_case() {
  local scenario=$1 branch=$2 variant=$3 rate=$4 blocks=$5
  shift 5
  git switch "codex/experiment-$branch"
  python bench_experiments.py run ../mixed.jsonl --model "$MODEL" \
    --seed "$seed" --rate "$rate" --batch-tokens 1024 --kv-blocks "$blocks" \
    --scenario "$scenario" --variant "$variant" \
    --output "../results/$scenario-$variant-$seed.json" "$@"
}

for seed in 42 43 44; do
  run_case online baseline baseline "$RATE" 128
  run_case online chunk-prefill chunk-prefill "$RATE" 128
  run_case online prefill-head prefill-head "$RATE" 128
  run_case online baseline no-chunk "$RATE" 128 --no-chunk-prefill

  run_case kv48 baseline baseline "$RATE" 48
  run_case kv48 kv-retention kv-retention "$RATE" 48
  run_case kv48 baseline no-prefix "$RATE" 48 --no-prefix-cache

  run_case offline baseline baseline inf 128
  run_case offline chunk-prefill chunk-prefill inf 128
  run_case offline kv-retention kv-retention inf 128
  run_case offline prefill-head prefill-head inf 128
  run_case offline baseline eager inf 128 --eager
done

python bench_experiments.py compare ../results/{online,kv48,offline}-*.json \
  | tee ../results/comparison.md
```

1024 token 的预算会切分 2304–3072 token 的长请求。对比 chunk 大小时，可用 `--batch-tokens 512` 或 `2048` 重跑整组，并为每个预算使用不同的 `--scenario`。如果 KV 压力场景的命中率或抢占差异很小，可以提高到达速率，再按同一参数重跑该场景。若显卡放不下指定块数，统一缩小该组所有命令的块数并修改场景名。每条请求必须能在设定容量内独立完成。

## 数据和指标

默认 160 条合成 token 序列，短输入约占一半，长输入和共享前缀输入各约占四分之一。共享请求循环使用四组 1024-token 前缀。每条输出固定为 JSONL 指定的 64–128 tokens，忽略 EOS。在线按 seed 生成 Poisson 到达时间，离线在 t=0 一起到达。同一 seed 各版本重放相同到达时间。数据 SHA-256 在所有版本、所有 seed 中相同。分支改变调度时也可能改变采样顺序，benchmark 校验完成数和每条输出长度。合成 token 用于观察服务性能，实际业务收益需要用业务请求另测。

| 指标 | 口径 |
| --- | --- |
| TTFT、队列时间 | 从计划到达起，分别计到首 token 和首次调度，包含引擎忙时的提交延迟 |
| TPOT、ITL | TPOT 是单请求首尾 token 之间的平均间隔。ITL 汇总逐 token 间隔 |
| E2E | 从计划到达到最后一个 token |
| 吞吐 | 完成请求数和输出 tokens 分别除以墙钟时长。在线计入空闲期，观察饱和吞吐用 offline |
| 前缀命中率 | 复用的 tokens 除以进入块分配的 tokens，包含抢占恢复。结合实际 prefill tokens 判断省掉多少计算 |
| 分块与抢占 | 统计 prefill / decode 步数、中间 chunk 步数和抢占次数。no-chunk 的中间 chunk 步数应为 0 |
| 显存 | 重放期间 PyTorch 峰值 allocated 和 reserved，含常驻模型及预分配的 KV 池 |

JSON 记录数据 SHA-256、commit、GPU、Torch、CUDA、实际 KV 块数和有效参数，以及总体与 short/long/shared 各组的 P50、P90、P99。固定 warmup 和加载在计时外，重放时仍可能遇到新形状的编译。每轮从冷的数据集前缀开始。KV 池容量固定时，保留策略的收益主要体现在命中率和计算量。

`compare` 按场景和 seed 配对，对比数据、GPU、环境与实际 KV 容量，输出每轮相对 baseline 改变量的中位数。延迟变化为负表示下降，输出吞吐变化为正表示上升，prefix hit 用百分点、抢占用次数。报告表同时看长请求和 shared 请求 TTFT，短请求 ITL 可从 JSON 的 `by_kind.short.itl_ms` 读取。每轮原始 JSON 一并保留。160 条适合快速对照，分组 P99 容易受单条请求影响，要稳定估计尾延迟可扩展到 640 条后重跑所有版本。
