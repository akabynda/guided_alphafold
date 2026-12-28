"""CPU checks for weighting and logging the standalone NMR objective."""

from unittest.mock import Mock

import pytest
import torch

from src.losses.multi_loss_function import MultiLossFunction


def _term(index, log):
    term = Mock(side_effect=lambda x, time, **kwargs: (x[index], None))
    term.wandb_log.return_value = log
    return term


@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("aux_weight", [None, 1.0, 0.25])
@pytest.mark.parametrize("options", [{}, {"apply_main_weight": True}])
def test_objective_and_gradient(weight, normalize, aux_weight, options):
    x = torch.tensor([10.0, 2.0], requires_grad=True)
    terms = [_term(0, {})]
    weights = [weight]
    main_factor = weight if options else 1.0
    expected = 10.0 * main_factor
    aux_factor = 0.0
    if aux_weight is not None:
        terms.append(_term(1, {}))
        weights.append(aux_weight)
        # Normalization detaches the raw ratio 10 / 2, even at zero main weight.
        aux_factor = aux_weight * (5.0 if normalize else 1.0)
        expected += 2.0 * aux_factor

    objective = MultiLossFunction(terms, weights, normalize, **options)
    total, raw, _ = objective(x, time=None)
    total.backward()
    assert total.item() == expected
    assert x.grad.tolist() == [main_factor, aux_factor]
    assert [value.item() for value in raw] == [10.0, 2.0][:len(terms)]


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_common_loss_uses_backward_value_with_incomplete_logs(weight):
    x = torch.tensor([10.0, 2.0], requires_grad=True)
    terms = [_term(0, {"loss": 10.0}), _term(1, {"violation": 2.0})]
    objective = MultiLossFunction(terms, [weight, 1.0], apply_main_weight=True)
    total, _, _ = objective(x, time=None)
    total.backward()
    log = objective.wandb_log(x, total_loss=total)
    assert log == {"loss": 10.0, "violation": 2.0, "common_loss": 10.0 * weight + 2.0}
    assert isinstance(log["common_loss"], float)
    for term in terms:
        term.wandb_log.assert_called_once_with(x)


def test_legacy_common_loss_uses_available_logs():
    terms = [_term(0, {"loss": 10.0}), _term(1, {"violation": 2.0})]
    objective = MultiLossFunction(terms, [0.5, 1.0])
    assert objective.wandb_log(None)["common_loss"] == 5.0
