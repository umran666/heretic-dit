"""Unit tests for Phase 3: Closed-form damage-minimizing least-squares editor."""

import pytest
import torch
import torch.nn as nn

from heretic_dit.architectures.diffusers_adapter import DiffusersModelAdapter
from heretic_dit.core.projector import project_weights, project_weights_, solve_preserve_lstsq
from heretic_dit.interfaces import EditSpec


@pytest.fixture
def toy_editor_data():
    torch.manual_seed(42)
    d_out, d_in = 32, 24
    n_e, n_p = 40, 100
    dtype = torch.float64

    W0 = torch.randn(d_out, d_in, dtype=dtype)
    c_e = torch.randn(n_e, d_in, dtype=dtype)
    c_a = torch.randn(n_e, d_in, dtype=dtype)
    c_p = torch.randn(n_p, d_in, dtype=dtype)

    return {
        "W0": W0,
        "c_e": c_e,
        "c_a": c_a,
        "c_p": c_p,
        "d_out": d_out,
        "d_in": d_in,
    }


def test_gamma_infinity_returns_identity(toy_editor_data):
    """Assertion (3): As gamma -> infinity, W* converges to W0."""
    d = toy_editor_data
    W_infty = solve_preserve_lstsq(
        d["W0"],
        c_e=d["c_e"],
        c_a=d["c_a"],
        c_p=d["c_p"],
        lambda_preserve=1.0,
        gamma_reg=1e9,
    )
    rel_diff = (W_infty - d["W0"]).norm() / d["W0"].norm()
    assert rel_diff < 1e-7


def test_large_lambda_preserves_outputs(toy_editor_data):
    """Assertion (2): When lambda is large, preserve outputs change < 1e-3 relative."""
    d = toy_editor_data
    W_edited = solve_preserve_lstsq(
        d["W0"],
        c_e=d["c_e"],
        c_a=d["c_a"],
        c_p=d["c_p"],
        lambda_preserve=1e5,
        gamma_reg=1e-3,
    )
    orig_preserve = d["c_p"] @ d["W0"].T
    new_preserve = d["c_p"] @ W_edited.T
    rel_change = (new_preserve - orig_preserve).norm() / orig_preserve.norm()
    assert rel_change < 1e-3


def test_concept_mapping_error_reduction(toy_editor_data):
    """Assertion (1): Concept mapping error drops significantly."""
    d = toy_editor_data
    W_edited = solve_preserve_lstsq(
        d["W0"],
        c_e=d["c_e"],
        c_a=d["c_a"],
        c_p=d["c_p"],
        lambda_preserve=0.1,
        gamma_reg=1e-3,
    )
    target_e = d["c_a"] @ d["W0"].T
    orig_err = (d["c_e"] @ d["W0"].T - target_e).norm()
    new_err = (d["c_e"] @ W_edited.T - target_e).norm()
    assert new_err < orig_err * 0.7  # Significant drop


def test_batched_3d_expert_weights():
    """Verify support for MoE 3D weights (experts, out_dim, in_dim)."""
    torch.manual_seed(42)
    E, d_out, d_in = 4, 16, 12
    W0 = torch.randn(E, d_out, d_in, dtype=torch.float64)
    c_e = torch.randn(30, d_in, dtype=torch.float64)
    c_a = torch.randn(30, d_in, dtype=torch.float64)
    c_p = torch.randn(50, d_in, dtype=torch.float64)

    W_star = solve_preserve_lstsq(
        W0,
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=2.0,
        gamma_reg=1e-2,
    )
    assert W_star.shape == (E, d_out, d_in)
    assert W_star.dtype == W0.dtype


def test_project_weights_integration_with_preserve_lstsq(toy_editor_data):
    """Verify project_weights and project_weights_ support preserve_lstsq mode."""
    d = toy_editor_data
    W_clone = d["W0"].clone()

    projected = project_weights(
        W_clone,
        mode="preserve_lstsq",
        c_e=d["c_e"],
        c_a=d["c_a"],
        c_p=d["c_p"],
        lambda_preserve=10.0,
        gamma_reg=1e-3,
    )
    assert projected.shape == W_clone.shape
    assert not torch.equal(projected, W_clone)

    # In-place version
    param = nn.Parameter(W_clone.clone())
    ptr = param.data_ptr()
    res = project_weights_(
        param,
        mode="preserve_lstsq",
        c_e=d["c_e"],
        c_a=d["c_a"],
        c_p=d["c_p"],
        lambda_preserve=10.0,
        gamma_reg=1e-3,
    )
    assert res is param
    assert param.data_ptr() == ptr
    torch.testing.assert_close(param.data, projected)


class DummyModel(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.attn2 = nn.Module()
        self.attn2.to_k = nn.Linear(in_features, out_features, bias=False)


def test_adapter_temporary_edit_with_preserve_lstsq():
    """Verify DiffusersModelAdapter can apply and rollback preserve_lstsq edits."""
    torch.manual_seed(42)
    in_dim, out_dim = 16, 16
    model = DummyModel(in_dim, out_dim)
    adapter = DiffusersModelAdapter(model)

    c_e = torch.randn(20, in_dim, dtype=torch.float32)
    c_a = torch.randn(20, in_dim, dtype=torch.float32)
    c_p = torch.randn(30, in_dim, dtype=torch.float32)

    orig_weight = model.attn2.to_k.weight.clone()

    spec = EditSpec(
        layers=["attn2.to_k"],
        alpha=1.0,
        mode="preserve_lstsq",
        c_e=c_e,
        c_a=c_a,
        c_p=c_p,
        lambda_preserve=5.0,
        gamma_reg=1e-3,
    )

    with adapter.temporary_edit(spec):
        edited_weight = model.attn2.to_k.weight
        assert not torch.equal(edited_weight, orig_weight)

    # Bit-exact restoration after context exit
    assert torch.equal(model.attn2.to_k.weight, orig_weight)
