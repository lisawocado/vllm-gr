# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-def,no-untyped-call,misc"
"""Ordinary requests paused around Beam batches (gr.greedy_steps_between_beams)."""

import random
from collections import defaultdict, deque
from dataclasses import replace

import msgspec
import numpy as np
import pytest
from vllm.config import SchedulerConfig
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from tests.helpers.beam_requests import make_batch_request
from tests.v1.engine.test_async_scheduling_scheduler import (
    _scheduler_inputs,
    packed_request,
    receipt,
    release_receipt,
)
from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions, UserKVConfig
from vllm_gr.config.scheduler import select_gr_scheduler
from vllm_gr.v1.beam.batch_contracts import (
    BeamBatchOutput,
    BeamBatchResult,
    BeamOutputSequence,
    BeamRequestOutput,
    GRAdmissionError,
)
from vllm_gr.v1.beam.dispatch import (
    GR_RETIRE_OUTPUT_ATTR,
    GR_STAGE_OUTPUT_ATTR,
    GR_WORKER_RESULT_ATTR,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
BLOCK = 16


def make_scheduler(tmp_path, steps=2, *, blocks=64, seqs=4, policy="fcfs"):
    native = SchedulerConfig(
        max_model_len=64,
        is_encoder_decoder=False,
        max_num_batched_tokens=64,
        max_num_seqs=seqs,
        async_scheduling=True,
        enable_chunked_prefill=False,
        policy=policy,
    )
    config, kv, structured = _scheduler_inputs(
        tmp_path, prefix_caching=True, scheduler_config=native
    )
    gr = GRConfig.from_vllm_config(config)
    replace(
        gr, deployment=replace(gr.deployment, greedy_steps_between_beams=steps)
    ).write_to_vllm_config(config)
    kv.num_blocks = config.cache_config.num_gpu_blocks = blocks
    select_gr_scheduler(config)
    scheduler_cls = config.scheduler_config.get_scheduler_cls()
    return scheduler_cls(config, kv, structured, block_size=BLOCK)


def native_request(request):
    if not hasattr(kv_cache_utils, "NONE_HASH"):
        kv_cache_utils.init_none_hash(sha256)
    hasher = kv_cache_utils.get_request_block_hasher(BLOCK, sha256)
    return Request.from_engine_core_request(packed_request(request), block_hasher=hasher)


def add_greedy(
    scheduler, name, prompt, max_tokens, *, priority=0, resumable=False, stop_token_ids=()
):
    request = make_batch_request().items[0].request
    request.request_id = name
    request.prompt_token_ids = np.array(prompt, dtype=np.int64)
    request.priority = priority
    request.sampling_params.max_tokens = max_tokens
    request.sampling_params.ignore_eos = True
    request.sampling_params.stop_token_ids = list(stop_token_ids)
    native = native_request(request)
    native.sampling_params._stop_token_ids_set = frozenset(stop_token_ids)
    native.resumable = resumable
    scheduler.add_request(native)


def add_beam(scheduler, name, prompts, *, priority=0):
    """Add one Beam batch with a member per prompt. The first member is called ``name``."""
    base = make_batch_request(3)
    items = []
    for index, prompt in enumerate(prompts):
        request = msgspec.structs.replace(
            base.items[0].request,
            request_id=name if not index else f"{name}:{index}",
            prompt_token_ids=np.array(prompt, dtype=np.int64),
            priority=priority,
        )
        request.sampling_params.ignore_eos = True
        request.sampling_params.stop_token_ids = []
        items.append(msgspec.structs.replace(base.items[0], item_index=index, request=request))
    batch = msgspec.structs.replace(base, batch_id=name, items=type(base.items)(items))
    for index, item in enumerate(items):
        native = native_request(item.request)
        native.gr_batch_request = batch
        native.gr_batch_member_index = index
        scheduler.add_request(native)


def next_token(tokens):
    return hash(tuple(tokens)) % 7 + 1


def generated(prompt, count, stop_token_ids=()):
    tokens = list(prompt)
    for _ in range(count):
        tokens.append(next_token(tokens))
        if tokens[-1] in stop_token_ids:
            break
    return tokens[len(prompt) :]


class Worker:
    """Simulated V2 worker that keeps request slots and checks every KV position it reads."""

    def __init__(self, scheduler, depth=2, fused_release=True):
        self.scheduler, self.depth, self.fused_release = scheduler, depth, fused_release
        self.queue, self.slots, self.kv = deque(), {}, {}
        self.outputs, self.finished, self.hits = defaultdict(list), {}, {}
        self.frames = []  # ("B" or "G", request IDs) per nonempty pass

    def execute(self, output):
        stages = getattr(output, GR_STAGE_OUTPUT_ATTR)
        for name in set(output.finished_req_ids) | set(output.preempted_req_ids or ()):
            self.slots.pop(name, None)
        for new in output.scheduled_new_reqs:
            tokens = list(map(int, new.prefill_token_ids))
            self.slots[new.req_id] = [tokens, list(new.block_ids[0]), new.num_computed_tokens]
            self.hits.setdefault(new.req_id, new.num_computed_tokens)
        cached = output.scheduled_cached_reqs
        for name, computed, blocks in zip(
            cached.req_ids, cached.num_computed_tokens, cached.new_block_ids
        ):
            self.slots[name][2] = computed
            if blocks is not None:
                self.slots[name][1].extend(blocks[0])
        assert len(self.slots) <= self.scheduler.max_num_active_reqs
        names = list(output.num_scheduled_tokens)
        if stages:
            (stage,) = stages.values()
            assert set(names) == set(stage.request_ids)  # never a mixed pass
        if names:
            self.frames.append(("B" if stages else "G", tuple(names)))
        return names, [self.run(name, output, bool(stages)) for name in names]

    def run(self, name, output, beam):
        tokens, blocks, computed = self.slots[name]
        known = len(tokens)
        for position in range(min(computed, known)):
            slot = blocks[position // BLOCK], position % BLOCK
            assert self.kv.get(slot) == hash(tuple(tokens[: position + 1])), (name, position)
        if beam and computed >= known:
            return [0]
        end = computed + output.num_scheduled_tokens[name]
        for position in range(computed, end):
            slot = blocks[position // BLOCK], position % BLOCK
            self.kv[slot] = hash(tuple(tokens[: position + 1]))
        if beam or end != known:
            return []
        tokens.append(next_token(tokens))
        return [tokens[-1]]

    def step(self):
        scheduler = self.scheduler
        if scheduler.should_schedule() and len(self.queue) < self.depth:
            output = scheduler.schedule()
            names, sampled = self.execute(output)
            self.queue.append((output, names, sampled))
            if len(self.queue) < self.depth and names:
                return
        if self.queue:
            self.consume()

    def consume(self):
        output, names, sampled = self.queue.popleft()
        stages = getattr(output, GR_STAGE_OUTPUT_ATTR)
        if getattr(output, GR_RETIRE_OUTPUT_ATTR, None) is not None:
            result = release_receipt(output)
        elif stages:
            result = self.beam_receipt(output, *stages.values())
        else:
            result = ModelRunnerOutput(req_ids=names, sampled_token_ids=sampled)
        for batch in self.scheduler.update_from_output(output, result).values():
            for item in batch.outputs:
                assert item.request_id not in self.finished
                self.outputs[item.request_id] += item.new_token_ids
                if item.finish_reason is not None:
                    self.finished[item.request_id] = item

    def beam_receipt(self, output, stage):
        last = stage.is_last_stage
        result = receipt(output, released=self.fused_release if last else None)
        if last:
            rows = tuple(
                BeamRequestOutput(
                    index, name, (BeamOutputSequence((4, 5, 6), -1.0, (0, 1, 2), "length", None),)
                )
                for index, name in enumerate(stage.request_ids)
            )
            terminal = BeamBatchResult(1, stage.session_id, BeamBatchOutput(rows), failure=None)
            receipts = getattr(result, GR_WORKER_RESULT_ATTR)
            receipts[stage.session_id] = replace(
                receipts[stage.session_id], terminal_result=terminal
            )
            if self.fused_release:
                for name in stage.request_ids:
                    self.slots.pop(name, None)
        return result

    def drain(self, limit=4000):
        while self.scheduler.has_requests() or self.queue:
            self.step()
            limit -= 1
            assert limit, ("stuck", list(self.scheduler.requests))
        return self

    @property
    def kinds(self):
        return "".join(kind for kind, _ in self.frames)


def assert_idle(scheduler, worker, free_blocks):
    assert not scheduler.requests and not scheduler._gr_v1_sessions and not worker.slots
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_blocks


@pytest.mark.parametrize("steps", [-1, True, 1.5, "2"])
def test_invalid_step_count(steps):
    with pytest.raises(ValueError, match="greedy_steps_between_beams"):
        DeploymentOptions(greedy_steps_between_beams=steps)


def test_setting_conflicts_with_beam_only():
    with pytest.raises(ValueError, match="requires gr.beam_only: false"):
        DeploymentOptions(greedy_steps_between_beams=1, beam_only=True)


def test_setting_conflicts_with_user_kv():
    deployment = DeploymentOptions(greedy_steps_between_beams=1)
    user_kv = UserKVConfig(enabled=True, namespace="n", max_users=1, max_blocks=1)
    with pytest.raises(ValueError, match="requires gr.user_kv.enabled: false"):
        GRConfig(deployment=deployment, user_kv=user_kv)


@pytest.mark.parametrize("beam_first", [True, False])
def test_default_rejects_overlap(tmp_path, beam_first):
    assert DeploymentOptions().greedy_steps_between_beams == 0
    scheduler = make_scheduler(tmp_path, 0)
    calls = [
        lambda: add_beam(scheduler, "beam", [[1] * 8]),
        lambda: add_greedy(scheduler, "greedy", [1] * 8, 4),
    ]
    first, second = calls if beam_first else reversed(calls)
    first()
    with pytest.raises(GRAdmissionError, match="cannot mix with ordinary"):
        second()


@pytest.mark.parametrize("members", [1, 2, 4])
@pytest.mark.parametrize("steps", [1, 2, 5])
def test_running_greedy_pauses_and_resumes(tmp_path, steps, members):
    scheduler = make_scheduler(tmp_path, steps, seqs=6)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    worker = Worker(scheduler)
    prompt = [3] * 17
    add_greedy(scheduler, "running", prompt, 40)
    for _ in range(3):
        worker.step()
    for name in ("b1", "b2", "b3"):
        add_beam(scheduler, name, [[index + 1] * 10 for index in range(members)])
    add_greedy(scheduler, "late", [2] * 5, 30)
    before = len(worker.frames)
    worker.drain()

    kinds = worker.kinds[before:]
    assert kinds.startswith("BBB" + "G" * steps + "BBB" + "G" * steps + "BBB" + "G" * steps)
    assert {len(names) for kind, names in worker.frames if kind == "B"} == {members}
    # The late request joins in the first ordinary pass, beside the resumed one.
    assert set(worker.frames[before + 3][1]) == {"running", "late"}
    assert worker.outputs["running"] == generated(prompt, 40)
    assert worker.outputs["late"] == generated([2] * 5, 30)
    for name in ("b1", "b2", "b3"):
        result = worker.finished[name].kv_transfer_params["gr_batch_result"]
        assert result.failure is None and len(result.output.items) == members
    assert_idle(scheduler, worker, free)


def test_greedy_runs_after_batch_that_started_alone(tmp_path):
    scheduler = make_scheduler(tmp_path)
    worker = Worker(scheduler)
    add_beam(scheduler, "b1", [[1] * 8])
    worker.step()
    add_greedy(scheduler, "greedy", [2] * 8, 8)
    add_beam(scheduler, "b2", [[3] * 8])
    worker.drain()
    assert worker.kinds.startswith("BBBGGBBBGG")


def test_beam_batch_reuses_kv_of_finished_greedy(tmp_path):
    scheduler = make_scheduler(tmp_path, seqs=6)
    worker = Worker(scheduler)
    prompt = [3] * 17
    text = prompt + generated(prompt, 17)
    add_greedy(scheduler, "source", prompt, 17)
    worker.drain()
    add_greedy(scheduler, "running", [2] * 5, 40)
    worker.step()
    add_beam(scheduler, "beam", [text[:20], text[:33]])
    worker.drain()
    assert (worker.hits["beam"], worker.hits["beam:1"]) == (16, 32)
    assert worker.outputs["running"] == generated([2] * 5, 40)


def test_beam_batch_waits_for_free_slots(tmp_path):
    scheduler = make_scheduler(tmp_path, steps=1, seqs=4)
    worker = Worker(scheduler)
    lengths = {"g0": 6, "g1": 12, "g2": 30, "g3": 30}
    for name, length in lengths.items():
        add_greedy(scheduler, name, [2] * 4, length)
    worker.step()
    add_beam(scheduler, "beam", [[1] * 8, [2] * 8])
    add_greedy(scheduler, "late", [5] * 4, 6)
    worker.drain()
    order = {
        name: i for i, (_, names) in reversed(list(enumerate(worker.frames))) for name in names
    }
    last = {name: i for i, (_, names) in enumerate(worker.frames) for name in names}
    # Two members need the slots of g0 and g1. The later request cannot take them first.
    assert last["g1"] < order["beam"] < order["late"]
    assert order["beam"] < last["g2"]
    assert all(worker.outputs[n] == generated([2] * 4, k) for n, k in lengths.items())


def test_preempted_greedy_keeps_its_place_while_batch_waits(tmp_path):
    scheduler = make_scheduler(tmp_path, steps=1, blocks=10)
    worker = Worker(scheduler)
    prompts = {f"g{index}": [index + 1] * 15 for index in range(4)}
    for name, prompt in prompts.items():
        add_greedy(scheduler, name, prompt, 30)
    for _ in range(4):
        worker.step()
    add_beam(scheduler, "beam", [[5] * 30, [6] * 30])
    add_greedy(scheduler, "late", [7] * 15, 3)
    while all(name in {r.request_id for r in scheduler.running} for name in prompts):
        worker.step()
    assert scheduler._gr_hold_new_ordinary
    waiting = [request.request_id for request in scheduler.waiting]
    assert waiting[0] == "g3" and waiting[-1] == "late"
    worker.drain()
    assert all(worker.outputs[n] == generated(p, 30) for n, p in prompts.items())


def test_native_pause_keeps_running_greedy_moving(tmp_path):
    scheduler = make_scheduler(tmp_path)
    worker = Worker(scheduler)
    add_greedy(scheduler, "running", [2] * 4, 12)
    worker.step()
    add_beam(scheduler, "beam", [[1] * 8])
    scheduler.set_pause_state(PauseState.PAUSED_NEW)
    for _ in range(11):  # No pass is spent on the batch that cannot start.
        worker.step()
    while worker.queue:
        worker.consume()
    assert worker.outputs["running"] == generated([2] * 4, 12)
    assert "B" not in worker.kinds
    scheduler.set_pause_state(PauseState.UNPAUSED)
    worker.drain()
    assert worker.finished["beam"].kv_transfer_params["gr_batch_result"].failure is None


@pytest.mark.parametrize("beam_first", [True, False])
def test_streaming_input_stays_separate(tmp_path, beam_first):
    scheduler = make_scheduler(tmp_path)
    calls = [
        lambda: add_beam(scheduler, "beam", [[1] * 8]),
        lambda: add_greedy(scheduler, "stream", [1] * 8, 4, resumable=True),
    ]
    first, second = calls if beam_first else reversed(calls)
    first()
    with pytest.raises(GRAdmissionError, match="streaming-input"):
        second()


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("seed", range(20))
def test_random_overlap(tmp_path, policy, seed):
    """Aborts, preemption, pauses and cache resets keep outputs, KV and slots intact."""
    rng = random.Random(seed)
    scheduler = make_scheduler(
        tmp_path,
        rng.choice([1, 2, 4]),
        blocks=rng.choice([9, 12, 20, 64]),
        seqs=rng.choice([4, 6]),
        policy=policy,
    )
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    worker = Worker(scheduler, rng.choice([1, 2, 3]), fused_release=rng.random() < 0.5)
    expected, aborted = {}, set()
    for number in range(150):
        action = rng.random()
        priority = rng.choice([0, 0, 1, 5]) if policy == "priority" else 0
        if action < 0.15 and len(scheduler.requests) < 14:
            prompt, count = [rng.choice([1, 2])] * rng.randint(1, 40), rng.randint(1, 20)
            stop = rng.sample(range(1, 8), rng.randint(0, 1))
            add_greedy(
                scheduler, f"g{number}", prompt, count, priority=priority, stop_token_ids=stop
            )
            expected[f"g{number}"] = generated(prompt, count, stop)
        elif action < 0.3 and len(scheduler.requests) < 14:
            members = rng.choice([1, 1, 2, 4])
            longest = 40 if members == 1 else 12
            prompts = [[rng.choice([1, 2])] * rng.randint(1, longest) for _ in range(members)]
            add_beam(scheduler, f"b{number}", prompts, priority=priority)
            expected[f"b{number}"] = None
        elif action < 0.34 and scheduler.requests:
            victim = rng.choice(list(scheduler.requests))
            aborted.add(victim.split(":")[0])
            scheduler.finish_requests([victim], RequestStatus.FINISHED_ABORTED)
        elif action < 0.36:
            scheduler.reset_prefix_cache(reset_running_requests=rng.random() < 0.5)
        elif action < 0.42:
            scheduler.set_pause_state(rng.choice([PauseState.PAUSED_NEW, PauseState.PAUSED_ALL]))
        elif action < 0.52:
            scheduler.set_pause_state(PauseState.UNPAUSED)
        if scheduler.has_requests() or worker.queue:
            worker.step()
    scheduler.set_pause_state(PauseState.UNPAUSED)
    worker.drain()
    assert_idle(scheduler, worker, free)
    for name, tokens in expected.items():
        if name not in aborted:
            assert name in worker.finished
            assert tokens is None or worker.outputs[name] == tokens
