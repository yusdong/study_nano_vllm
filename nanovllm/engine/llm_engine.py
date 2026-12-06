import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.outputs import StepOutput


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.prefill_tokens = 0
        self.prefill_steps = 0
        self.partial_prefill_steps = 0
        self.decode_steps = 0
        self.mixed_steps = 0
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq.seq_id

    def step(self) -> tuple[list[StepOutput], int]:
        """Run one scheduling step and return per-request incremental outputs.

        The returned :class:`StepOutput` objects only contain the tokens
        produced in this step (``new_token_ids``) and the running request state,
        so a custom serving/benchmark loop can stream tokens, measure TTFT/TPOT
        and submit new requests between steps.
        """
        seqs, is_prefill = self.scheduler.schedule()
        # step 的正值沿用 prefill token 计数；混合轮同时计入含 decode 的步数。
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill) if is_prefill else -len(seqs)
        if is_prefill:
            if any(not seq.is_prefill for seq in seqs):
                self.mixed_steps += 1
                self.decode_steps += 1
            self.prefill_tokens += num_tokens
            self.prefill_steps += 1
            self.partial_prefill_steps += any(
                seq.num_cached_tokens + seq.num_scheduled_tokens < seq.num_tokens for seq in seqs
            )
            scheduled_time = perf_counter()
            for seq in seqs:
                if seq.metrics.first_scheduled_time is None:
                    seq.metrics.first_scheduled_time = scheduled_time
        else:
            self.decode_steps += 1
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # the sampler has already synced with the GPU, so the tokens are available at this moment
        token_time = perf_counter()
        produced = self.scheduler.postprocess(seqs, token_ids, is_prefill)
        for seq in produced:
            seq.metrics.record_token(token_time, seq.is_finished)
        outputs = [
            StepOutput(seq.seq_id, [seq.last_token], seq.num_completion_tokens, seq.is_finished, seq.metrics)
            for seq in produced
        ]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        request_ids = [self.add_request(prompt, sp) for prompt, sp in zip(prompts, sampling_params)]
        token_ids = {request_id: [] for request_id in request_ids}
        metrics = {request_id: None for request_id in request_ids}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            outputs, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for output in outputs:
                token_ids[output.request_id].extend(output.new_token_ids)
                if output.finished:
                    metrics[output.request_id] = output.metrics
                    pbar.update(1)
        pbar.close()
        outputs = [
            {
                "request_id": request_id,
                "text": self.tokenizer.decode(token_ids[request_id]),
                "token_ids": token_ids[request_id],
                "metrics": metrics[request_id],
            }
            for request_id in request_ids
        ]
        return outputs
