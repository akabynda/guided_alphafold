#!/usr/bin/env python3
# This software, "guided_alphafold", © 2026, ETH Zurich, created by Advaith Maddipatla,
# Nadav Bojan Sellam, Meital Bojan, Volodymyr Masalitin, Sanketh Vedula, Paul Schanda,
# Ailie Marx, Alexander M. Bronstein, is licensed under the ETH Non-Commercial
# No-Distribution Licence (the "Licence"); you may not use this software except in
# compliance with the Licence. You may obtain a copy of the Licence text at:
# https://transfer.ethz.ch/researchers/noncommercial/ncnd-license.html

"""Lightweight tests for quadratic NOE losses and OR reduction (CPU-only, no model weights)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.losses.nmr_loss_function import NMRLossFunction

# Rows 0 and 1 form one ambiguous OR group (H-HB2 | H-HB3); row 2 is a group on its own.
UB = 2.507
LB = 1.907


def _loss(reduction="mean") -> NMRLossFunction:
    # Bypass __init__: only the state used by the reduction is needed.
    loss = NMRLossFunction.__new__(NMRLossFunction)
    loss.noe_reduction = reduction
    or_ids = torch.tensor([4.0, 4.0, 7.0])
    loss.single_chain_mask_np = np.ones(3, dtype=bool)
    loss.multi_chain_mask_np = np.zeros(3, dtype=bool)
    loss.within_chain_unique_or, loss.within_chain_inverse_or_indices = torch.unique(
        or_ids, return_inverse=True
    )
    loss.upper_bound = torch.tensor([UB, UB, 3.0])
    loss.lower_bound = torch.tensor([LB, LB, 1.8])
    return loss


def _reduce(dist, mask=None):
    mask = torch.ones(3, dtype=torch.bool) if mask is None else mask
    return _loss()._compute_bound_losses(dist, mask, within_chain=True)


def test_quadratic_loss_and_gradient_per_group() -> None:
    # The OR group selects a 0.25 Å deficit over a 1 Å excess. Group 2 exceeds by 2 Å.
    dist = torch.tensor([[LB - 0.25, UB + 1.0, 5.0]], requires_grad=True)
    ub_val, lb_val, ub_or, lb_or = _reduce(dist)
    torch.testing.assert_close(ub_or, torch.tensor([[0.0, 2.0]]))
    torch.testing.assert_close(lb_or, torch.tensor([[0.25, 0.0]]))
    torch.testing.assert_close(ub_val, torch.tensor(2.0))
    torch.testing.assert_close(lb_val, torch.tensor(0.03125))

    (ub_val + lb_val).backward()
    torch.testing.assert_close(dist.grad, torch.tensor([[-0.25, 0.0, 2.0]]))


def test_at_bounds_has_zero_loss_and_gradient() -> None:
    dist = torch.tensor([[LB, UB + 1.0, 3.0], [LB - 1.0, UB, 1.8]], requires_grad=True)
    ub_val, lb_val, _, _ = _reduce(dist)
    assert ub_val.item() == lb_val.item() == 0.0
    (ub_val + lb_val).backward()
    assert torch.count_nonzero(dist.grad) == 0


def test_ensemble_distances_are_averaged_before_penalizing() -> None:
    loss = _loss()
    loss.device = "cpu"
    loss.iid_loss = False
    # Distances average to [2.2, 3.5, 4.5]: the OR group is satisfied only on average.
    distances = torch.tensor([[1.0, 3.5, 2.0], [3.4, 3.5, 7.0]], requires_grad=True)
    coords = distances.unsqueeze(-1) * torch.tensor([1.0, 0.0, 0.0])
    with patch.object(loss, "_gather_coords_indices", return_value=(coords, torch.zeros_like(coords))):
        ub_val, lb_val, _, _ = loss._evaluate_index_block([0, 1, 2], None, None)

    torch.testing.assert_close(ub_val + lb_val, torch.tensor(1.125))  # 1.5² / 2 groups
    (ub_val + lb_val).backward()
    torch.testing.assert_close(distances.grad, torch.tensor([[0.0, 0.0, 0.75], [0.0, 0.0, 0.75]]))


def test_members_cannot_split_bounds() -> None:
    # Member 0 is too close and member 1 is too far: no member lies inside [lb, ub].
    dist = torch.tensor([[1.2, 3.5, 2.5]], requires_grad=True)
    ub_val, lb_val, ub_or, lb_or = _reduce(dist)
    expected = min(LB - 1.2, 3.5 - UB)
    assert abs((ub_or + lb_or)[0, 0].item() - expected) < 1e-5
    assert ub_or[0, 0].item() == 0.0
    assert abs(lb_or[0, 0].item() - expected) < 1e-5
    assert (ub_or + lb_or)[0, 1].item() == 0.0

    (ub_val + lb_val).backward()
    # Only the selected member (the one too close) is pushed, and it is pushed outward.
    assert dist.grad[0, 0] < 0
    assert dist.grad[0, 1] == 0 and dist.grad[0, 2] == 0


def test_satisfied_member_gives_zero_loss() -> None:
    _, _, ub_or, lb_or = _reduce(torch.tensor([[2.2, 3.5, 2.5]]))
    assert (ub_or + lb_or).abs().sum().item() == 0.0


def test_tie_keeps_total() -> None:
    _, _, ub_or, lb_or = _reduce(torch.tensor([[LB - 0.5, UB + 0.5, 2.5]]))
    assert abs((ub_or + lb_or)[0, 0].item() - 0.5) < 1e-5
    assert ub_or[0, 0].item() == 0.0


def test_unresolved_member_is_skipped() -> None:
    mask = torch.tensor([True, False, True])
    _, _, ub_or, lb_or = _reduce(torch.tensor([[1.2, 2.5]]), mask)
    assert abs(lb_or[0, 0].item() - (LB - 1.2)) < 1e-5


def test_batched_rows_reduce_independently() -> None:
    _, _, ub_or, lb_or = _reduce(torch.tensor([[1.2, 3.5, 2.5], [2.2, 3.5, 2.5]]))
    total = ub_or + lb_or
    assert total[0, 0].item() > 0 and total[1, 0].item() == 0.0


@pytest.mark.parametrize("iid", [False, True])
@pytest.mark.parametrize("copies", [1, 3])
def test_group_sum_scales_loss_and_gradient_not_batch(iid, copies):
    # Different alternatives win in the two iid rows. In the ensemble their
    # first alternative is satisfied on average; group 2 exceeds by 1 Å.
    rows = torch.tensor([[LB - 0.5, UB + 1.0, 5.0], [UB + 1.0, LB - 0.25, 3.0]])
    def evaluate(reduction):
        distances = rows.repeat(copies, 1).requires_grad_()
        coords = distances.unsqueeze(-1) * torch.tensor([1.0, 0.0, 0.0])
        loss = _loss(reduction)
        loss.device = "cpu"
        loss.iid_loss = iid
        with patch.object(loss, "_gather_coords_indices", return_value=(coords, torch.zeros_like(coords))):
            ub, lb, ub_or, lb_or = loss._evaluate_index_block([0, 1, 2], None, None)
        value = ub + lb
        grad, = torch.autograd.grad(value, distances)
        return value, grad, ub_or + lb_or

    total, grad, violations = evaluate("sum")
    mean, mean_grad, mean_violations = evaluate("mean")
    torch.testing.assert_close(total, torch.tensor((0.25 + 4 + 0.0625) / 2 if iid else 1.0))
    expected = [[-0.5, 0, 2], [0, -0.25, 0]] if iid else [[0., 0., 1.], [0., 0., 1.]]
    torch.testing.assert_close(grad, torch.tensor(expected).repeat(copies, 1) / copies)
    torch.testing.assert_close(violations, mean_violations)
    torch.testing.assert_close(total, 2 * mean)
    torch.testing.assert_close(grad, 2 * mean_grad)


def test_invalid_reduction_fails_before_loading_restraints():
    with pytest.raises(ValueError, match="noe_reduction.*sum.*mean"):
        NMRLossFunction(None, None, noe_reduction="median")


@pytest.mark.parametrize("configured,override,expected", [
    (None, None, "sum"), ("mean", None, "mean"), ("sum", "mean", "mean"), ("mean", "sum", "sum"),
])
def test_generated_nmr_configs(tmp_path, monkeypatch, configured, override, expected):
    from src.utils.process_pipeline_inputs import preprocess_nmr_inputs as inputs

    monkeypatch.chdir(tmp_path)
    baseline = yaml.safe_load((ROOT / "pipeline_configurations/nmr_baseline.yaml").read_text())
    nmr = baseline["loss_function"]["nmr_loss_function"]
    assert nmr.pop("noe_reduction") == "sum"
    if configured is not None:
        nmr["noe_reduction"] = configured
    path = tmp_path / "baseline.yaml"
    path.write_text(yaml.safe_dump(baseline))
    metadata = tmp_path / "metadata/toy/toy.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text('{"seq":"AAA"}')
    kwargs = dict(baseline_config_file_path=path, noe_reduction=override)
    deposited = inputs.create_nmr_configuration_file_from_baseline("toy", ".", "out", None, None, **kwargs)
    custom = inputs.create_nmr_configuration_file_from_custom_inputs(
        "custom", "AAA", "toy.csv", "out", None, None, **kwargs
    )
    for output in (deposited, custom):
        config = yaml.safe_load(Path(output).read_text())
        assert config["loss_function"]["nmr_loss_function"]["noe_reduction"] == expected


@pytest.mark.parametrize("args,entry", [
    (["toy"], "preprocess_nmr_inputs"),
    (["--conformation_id", "toy", "--sequence", "AAA", "--restraints", "toy.csv"],
     "preprocess_custom_nmr_inputs"),
])
def test_cli_reduction_reaches_preprocessing(args, entry):
    # Stop at the preprocessing boundary, before any file, network or model access.
    with patch.dict(sys.modules, {"experiment_manager": Mock(), "src.metrics.nmr_metrics": Mock()}):
        import run_nmr

        with patch.object(run_nmr, entry, side_effect=StopIteration) as preprocess:
            with patch.object(sys, "argv", ["run_nmr.py", *args, "--noe-reduction", "mean"]):
                with pytest.raises(StopIteration):
                    run_nmr.main()
            assert preprocess.call_args.kwargs["noe_reduction"] == "mean"
            with patch.object(sys, "argv", ["run_nmr.py", *args, "--noe-reduction", "median"]):
                with pytest.raises(SystemExit) as error:
                    run_nmr.main()
            assert error.value.code == 2
            preprocess.assert_called_once()


if __name__ == "__main__":
    test_quadratic_loss_and_gradient_per_group()
    test_at_bounds_has_zero_loss_and_gradient()
    test_ensemble_distances_are_averaged_before_penalizing()
    test_members_cannot_split_bounds()
    test_satisfied_member_gives_zero_loss()
    test_tie_keeps_total()
    test_unresolved_member_is_skipped()
    test_batched_rows_reduce_independently()
    print("TEST_NMR_OR_REDUCTION_OK")
