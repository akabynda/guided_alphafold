"""CPU checks for standalone NMR guidance, without model or network access."""

import math
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.guidance import smooth_nmr_gradient
from src.utils.io import load_config
from src.utils.process_pipeline_inputs import preprocess_nmr_inputs as inputs


def test_all_atoms_and_coordinates_share_one_norm():
    g = torch.tensor([[[3., 0., 0.], [0., -4., 12.]]])
    torch.testing.assert_close(smooth_nmr_gradient(g, 13), g / (13 * math.sqrt(2)))


@pytest.mark.parametrize("eps", [1e-30, 1e-4])
def test_small_gradients_neighbors_and_common_scale(eps):
    r = torch.tensor([0., 1e-30, 1e-8, 9.999e-5, 1e-4, 1.0001e-4, 3.])
    g = r[:, None, None] * torch.tensor([1., 0., 0.])
    result = smooth_nmr_gradient(g, eps)
    expected = torch.tensor([x / math.hypot(x, eps) for x in r.tolist()])
    torch.testing.assert_close(result[:, 0, 0], expected, rtol=2e-7, atol=0)
    separate = torch.cat([smooth_nmr_gradient(row, eps) for row in g.split(1)])
    torch.testing.assert_close(result, separate, rtol=0, atol=0)
    torch.testing.assert_close(smooth_nmr_gradient(207 * g, 207 * eps), result,
                               rtol=2e-7, atol=0)


@pytest.mark.parametrize("eps", [0, -1, math.nan, math.inf, -math.inf, True, "1", [1], None])
def test_invalid_eps(eps):
    with pytest.raises(ValueError, match="guidance_eps"):
        smooth_nmr_gradient(torch.zeros(1, 1, 3), eps)


@pytest.mark.parametrize("literal", ["false", "true", "null", "bad", ".nan", ".inf", "0", "-1e-4", "[1]"])
def test_invalid_yaml_eps(literal):
    config = yaml.safe_load(f"diffusion_process:\n  guidance:\n    guidance_eps: {literal}")
    with pytest.raises(ValueError, match="guidance_eps"):
        inputs._set_guidance_eps(config, None)


@pytest.fixture(params=[
    ["toy"],
    ["--conformation_id", "toy", "--sequence", "AAA", "--restraints", "toy.csv"],
])
def cli_args(request):
    return request.param


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "true", "bad"])
def test_invalid_cli_eps_before_preprocessing(cli_args, value, monkeypatch):
    with patch.dict(sys.modules, {"experiment_manager": Mock(), "src.metrics.nmr_metrics": Mock()}):
        import run_nmr

        monkeypatch.setattr(sys, "argv", ["run_nmr.py", *cli_args, "--guidance-eps", value])
        with patch.object(run_nmr, "preprocess_nmr_inputs") as deposited, \
                patch.object(run_nmr, "preprocess_custom_nmr_inputs") as custom:
            with pytest.raises(SystemExit) as error:
                run_nmr.main()
            assert error.value.code == 2
            deposited.assert_not_called()
            custom.assert_not_called()


@pytest.mark.parametrize("configured,override,expected", [
    (None, None, None),
    ("1e-4", None, 1e-4),
    ("1.0e-4", None, 1e-4),
    (None, "0.125", 0.125),
    ("1e-4", "2e-3", 2e-3),
])
def test_cli_to_saved_config(cli_args, configured, override, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    baseline = Path("pipeline_configurations/nmr_baseline.yaml")
    baseline.parent.mkdir()
    content = (ROOT / baseline).read_text()
    if configured is not None:
        content = content.replace("  guidance:\n", f"  guidance:\n    guidance_eps: {configured}\n")
    baseline.write_text(content)
    monkeypatch.setattr(inputs, "DEFAULT_NMR_BASELINE_CONFIG", baseline)
    Path("nmr_pipeline_inputs/restraints/toy").mkdir(parents=True)
    for name in ("download_nmr_restraints", "download_pdb_file", "fix_pdb",
                 "prepare_custom_restraints"):
        monkeypatch.setattr(inputs, name, Mock(return_value="toy.csv"))
    monkeypatch.setattr(inputs, "get_amino_acid_sequence", lambda _: "AAA")
    monkeypatch.setattr(inputs, "get_polymer_chain_sequences", lambda _: ["AAA"])
    monkeypatch.setattr(inputs, "extract_distance_restraints",
                        Mock(return_value=Mock(shape=(1, 1))))

    with patch.dict(sys.modules, {"experiment_manager": Mock(), "src.metrics.nmr_metrics": Mock()}):
        import run_nmr

        def check_config(path):
            config = load_config(path)
            assert getattr(config.diffusion_process.guidance, "guidance_eps", None) == expected
            raise StopIteration

        with patch.object(run_nmr, "load_config", side_effect=check_config):
            flags = [] if override is None else ["--guidance-eps", override]
            monkeypatch.setattr(sys, "argv", ["run_nmr.py", *cli_args, *flags])
            with pytest.raises(StopIteration):
                run_nmr.main()


@pytest.mark.parametrize("types,normalize,r,eps,denominator", [
    (["nmr"], True, 3., 4., 5.),
    (["nmr"], False, 3., 4., 1.),
    (["nmr"], True, 3., None, 3.),
    (["cryoesp", "nmr"], True, 3., 4., 3.),
    (["cryoesp", "nmr"], True, 3e-8, 4e-8, 1.),
    (["cryoesp"], True, 3., 4., 3.),
    (["density"], True, 3., 4., 3.),
])
def test_guidance_step(types, normalize, r, eps, denominator):
    g = torch.tensor([[[r, 0., 0.]]])
    actual = _guidance_step(types, normalize, g, eps)
    delta = torch.tensor([[[0., 0., 7.]]])
    expected = -delta - 0.5 * 0.25 * (7 if normalize else 1) * g / denominator
    torch.testing.assert_close(actual, expected, rtol=2e-7, atol=0)


@pytest.mark.parametrize("eps,small,large", [(4e-8, 0.6, 1.), (None, 3e-8, 1.)])
def test_tiny_guidance_step_alone_and_with_large_neighbor(eps, small, large):
    g = torch.tensor([[[3e-8, 0., 0.]], [[3., 0., 0.]]])
    alone = _guidance_step(["nmr"], True, g[:1], eps)
    together = _guidance_step(["nmr"], True, g, eps)
    # The base step has no X component, so even the legacy update is measurable.
    expected_x = -0.5 * 0.25 * 7 * torch.tensor([small, large])
    torch.testing.assert_close(together[:, 0, 0], expected_x, rtol=2e-7, atol=0)
    torch.testing.assert_close(alone, together[:1], rtol=0, atol=0)


def _guidance_step(types, normalize, g, eps):
    # Only the arithmetic of the real step is needed; replace model dependencies.
    with patch.dict(sys.modules, {name: Mock() for name in (
        "src.runner.inference", "src.protenix.data.infer_data_pipeline",
        "src.protenix.model.sample_confidence", "src.utils.relaxation",
    )}):
        from experiment_manager import ExperimentManager
        from src.utils.non_diffusion_model_manager import ProtenixModelManager

    manager = ExperimentManager.__new__(ExperimentManager)
    config = manager.config = load_config(ROOT / "pipeline_configurations/nmr_baseline.yaml")
    config.loss_function.loss_function_type = types
    config.general.recycle_structures.should_recycle = False
    config.general.denoiser_time_index = -1
    config.model_manager.diffusion_N = 2
    guidance = config.diffusion_process.guidance
    guidance.normalize_gradients = normalize
    guidance.guidance_direction_scale_factor = 0.25
    guidance.step_size = 0.5
    if eps is not None:
        guidance.guidance_eps = eps
    manager.receipt_ledger = None
    step = manager.model_manager = ProtenixModelManager.__new__(ProtenixModelManager)
    step.noise_schedule = torch.tensor([2., 1.])
    step.get_t_hat = lambda _: torch.tensor(2.)
    step.step_scale_eta = 1.
    delta = torch.tensor([[[0., 0., 7.]]])
    step.get_x_0_hat_from_x_noisy = lambda x, **kw: x - 2 * delta
    manager.loss_function = Mock(side_effect=lambda x, *a, **kw: ((x * g).sum(), {}, None))
    step.get_x_noisy = Mock(side_effect=StopIteration)
    with pytest.raises(StopIteration):
        manager.run_full_diffusion_process(torch.zeros_like(g))
    return step.get_x_noisy.call_args.args[0]
