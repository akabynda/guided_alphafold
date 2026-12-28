"""Exercise the real manager and loss aggregator on synthetic CPU steps."""

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    losses = ModuleType("src.losses")
    losses.__path__ = [str(ROOT / "src/losses")]
    stubs = {name: Mock() for name in (
        "wandb", "gemmi", "src.protenix.metrics.rmsd", "src.utils.aa_bonded_pairs",
        "src.utils.relaxation", "src.utils.io", "src.utils.non_diffusion_model_manager",
        "src.utils.run_receipts", "src.losses.abstract_loss_funciton",
    )}
    stubs["src.losses.abstract_loss_funciton"].AbstractLossFunction = object
    stubs["src.losses"] = losses
    with patch.dict(sys.modules, stubs):
        sys.modules.pop("experiment_manager", None)
        from src.losses.multi_loss_function import MultiLossFunction

        losses.MultiLossFunction = MultiLossFunction
        import experiment_manager

        yield experiment_manager


@pytest.mark.parametrize("types,weight,expected,logged", [
    (["nmr"], 0.5, 7, 7),
    (["nmr"], 0, 2, 2),
    (["density"], 0.5, 12, 5),
    (["cryoesp"], 0.5, 12, 5),
    (["cryoesp", "nmr"], 0.5, 17, 10),
    (["nmr", "cryoesp"], 0.5, 17, 10),
])
def test_step_objective_and_log(experiment, monkeypatch, types, weight, expected, logged):
    manager = experiment.ExperimentManager.__new__(experiment.ExperimentManager)
    manager.device = "cpu"
    manager.receipt_ledger = None
    config = manager.config = Mock()
    config.general.recycle_structures.should_recycle = False
    config.general.denoiser_time_index = -1
    config.general.apply_diffusion_guidance = True
    config.model_manager.diffusion_N = 3
    config.protein.residue_range = [[1, 1]]
    config.diffusion_process.guidance.normalize_gradients = False
    config.diffusion_process.guidance.guidance_direction_scale_factor = 1
    cfg = config.loss_function
    cfg.loss_function_type = types
    cfg.normalize_losses_by_main_loss = False
    cfg.violation_loss_weight = 1
    cfg.bond_length_loss_weight = 0
    cfg.cryoesp_loss_function.log_bond_length_loss = False
    model = manager.model_manager = Mock()
    model.get_x_0_hat_from_x_noisy.side_effect = lambda x, **kw: x
    model.get_x_t_from_x_0_hat.side_effect = lambda x, *a, **kw: x
    model.get_x_noisy.side_effect = lambda x, **kw: x + 1

    for kind, name in (("nmr", "NMRLossFunction"), ("density", "DensityGuidanceLossFunction"),
                       ("cryoesp", "CryoEM_ESP_GuidanceLossFunction")):
        getattr(cfg, kind + "_loss_function").weight = weight
        component = Mock(side_effect=lambda x, t, **kw: (10 * x.sum(), None))
        component.wandb_log.side_effect = lambda x: {"loss": 10 * x.item()}
        monkeypatch.setattr(experiment, name, Mock(return_value=component), raising=False)

    # Only the second step replaces coordinates and logs again.
    geometry = Mock(side_effect=lambda x, t, **kw: (2 * x.sum(), x + 1 if t else None))
    geometry.wandb_log.side_effect = lambda x: {"violation loss": 2 * x.item()}
    monkeypatch.setattr(experiment, "ViolationLossFunction", Mock(return_value=geometry), raising=False)
    manager.loss_function = manager._get_loss_function()
    backward = []
    original = torch.Tensor.backward

    def record_backward(value):
        backward.append(value)
        original(value)

    monkeypatch.setattr(torch.Tensor, "backward", record_backward)
    with patch.object(manager.loss_function, "wandb_log", wraps=manager.loss_function.wandb_log) as log:
        manager.run_full_diffusion_process(torch.ones(1, 1, 1))

    assert [v.item() for v in backward] == [expected, 2 * expected]
    calls = log.call_args_list
    assert len(calls) == 3
    for call, index in zip(calls, [0, 1, 1]):
        if types == ["nmr"]:
            assert call.kwargs["total_loss"] is backward[index]
        else:
            assert not call.kwargs
    records = [c.args[0] for c in experiment.wandb.log.call_args_list if c.args[0]]
    assert records == [
        {"loss": 10, "violation loss": 2, "common_loss": logged},
        {"loss": 30, "violation loss": 6, "common_loss": (2 if types == ["nmr"] else 3) * logged},
    ]
