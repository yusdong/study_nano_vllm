from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.enable_chunked_prefill = config.enable_chunked_prefill
        self.enable_mixed_batching = config.enable_mixed_batching
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size, config.enable_prefix_cache,
        )
        self.prefix_query_tokens = 0
        self.prefix_hit_tokens = 0
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # 混合轮先选已在出字的请求。留一个序列位置和至少一个 token 给等待队首。
        # 只给能直接 append 的请求预留 KV，避免为拼出混合批主动触发抢占。
        if self.enable_mixed_batching and self.enable_chunked_prefill and self.waiting and self.running:
            decode = []
            limit = min(self.max_num_seqs, self.max_num_batched_tokens) - 1
            for seq in self.running:
                if len(decode) >= limit or not self.block_manager.can_append(seq):
                    break
                self.block_manager.may_append(seq)
                seq.is_prefill = False
                seq.num_scheduled_tokens = 1
                decode.append(seq)
            if decode:
                prefill = self.schedule_prefill(
                    self.max_num_seqs - len(decode), self.max_num_batched_tokens - len(decode),
                )
                # True 表示使用变长 attention；纯 decode 仍走 CUDA Graph。
                return decode + prefill, bool(prefill)

        prefill = self.schedule_prefill(self.max_num_seqs, self.max_num_batched_tokens)
        if prefill:
            return prefill, True
        return self.schedule_decode()

    def schedule_prefill(self, max_seqs: int, token_budget: int) -> list[Sequence]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < max_seqs:
            seq = self.waiting[0]
            remaining = token_budget - num_batched_tokens
            if remaining <= 0:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                self.prefix_query_tokens += seq.num_tokens
                self.prefix_hit_tokens += seq.num_cached_tokens
            # With chunking disabled, a prompt larger than the budget runs alone.
            seq.num_scheduled_tokens = min(num_tokens, remaining) if self.enable_chunked_prefill else num_tokens
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        return scheduled_seqs

    def schedule_decode(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        if not self.running:
            raise RuntimeError("No request can be scheduled with the available KV blocks")
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        if not scheduled_seqs:
            # The last running request was preempted at a block boundary.
            return self.schedule()
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.metrics.num_preemptions += 1
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool) -> list[Sequence]:
        """Append sampled tokens and return the seqs that produced a token this step."""
        produced = []
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            # 同一轮里的 decode 也会产出 token；只有未完成的 prompt chunk 需要跳过。
            if seq.is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            produced.append(seq)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
        return produced
