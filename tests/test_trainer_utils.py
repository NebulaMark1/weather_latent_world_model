from __future__ import annotations

import pytest
import torch

from sevir_hwlm.trainers.checkpoint import atomic_torch_save, load_torch_state
from sevir_hwlm.trainers.scheduler import WarmupCosineLR
from sevir_hwlm.trainers.trainer import EpochPermutationSampler


def test_warmup_cosine_schedule_and_state() -> None:
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=0.1)
    scheduler = WarmupCosineLR(
        opt, total_steps=10, warmup_steps=2, base_lr=0.1, min_lr=0.0
    )
    assert opt.param_groups[0]["lr"] == pytest.approx(0.05)
    scheduler.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1)
    for _ in range(8):
        scheduler.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)

    state = scheduler.state_dict()
    p2 = torch.nn.Parameter(torch.zeros(1))
    opt2 = torch.optim.SGD([p2], lr=0.1)
    scheduler2 = WarmupCosineLR(
        opt2, total_steps=10, warmup_steps=2, base_lr=0.1, min_lr=0.0
    )
    scheduler2.load_state_dict(state)
    assert scheduler2.step_count == scheduler.step_count
    assert opt2.param_groups[0]["lr"] == pytest.approx(scheduler.lr_at(10))


def test_epoch_sampler_permutation_and_offset() -> None:
    sampler = EpochPermutationSampler(num_samples=10, seed=3, batch_size=3)
    first = list(sampler)
    assert sorted(first) == list(range(10))

    sampler.set_epoch(0, offset_batches=1)
    assert list(sampler) == first[3:]

    sampler.set_epoch(0, offset_batches=0)
    assert list(sampler) == first

    sampler.set_epoch(1)
    assert sorted(list(sampler)) == list(range(10))


def test_atomic_checkpoint_roundtrip(tmp_path) -> None:
    path = tmp_path / "state.pt"
    state = {"x": torch.arange(3), "meta": {"epoch": 1}}
    atomic_torch_save(state, path)
    loaded = load_torch_state(path)
    assert torch.equal(loaded["x"], state["x"])
    assert loaded["meta"] == state["meta"]
