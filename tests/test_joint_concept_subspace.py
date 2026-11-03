"""Unit tests for joint_concept_subspace implementation in heretic_dit.core.subspace."""

import pytest
import torch
from heretic_dit.core.subspace import joint_concept_subspace


def test_joint_concept_subspace_basic():
    d = 64
    torch.manual_seed(42)

    # Concept 1: 2-dim subspace
    v1, _ = torch.linalg.qr(torch.randn(d, 2, dtype=torch.float64))
    # Concept 2: 2-dim subspace
    v2, _ = torch.linalg.qr(torch.randn(d, 2, dtype=torch.float64))

    joint_basis, rank, s = joint_concept_subspace([v1, v2])

    assert joint_basis.shape[0] == d
    assert joint_basis.shape[1] == 4  # Generic random subspaces in R^64 are linearly independent -> rank 4
    assert rank == 4

    # Orthonormality: V^T @ V = I
    gram = joint_basis.T @ joint_basis
    assert torch.allclose(gram, torch.eye(4, dtype=torch.float64), atol=1e-12)

    # Annihilation guarantee: (I - P) @ V_m == 0
    p = joint_basis @ joint_basis.T
    f = torch.eye(d, dtype=torch.float64) - p

    assert torch.allclose(f @ v1, torch.zeros_like(v1), atol=1e-12)
    assert torch.allclose(f @ v2, torch.zeros_like(v2), atol=1e-12)


def test_joint_concept_subspace_shared_dimensions():
    """Verify that collinear/overlapping directions are correctly handled without rank inflation."""
    d = 32
    torch.manual_seed(101)

    # Shared vector e1
    e1 = torch.zeros(d, 1, dtype=torch.float64)
    e1[0, 0] = 1.0

    # Concept 1: [e1, e2]
    e2 = torch.zeros(d, 1, dtype=torch.float64)
    e2[1, 0] = 1.0
    v1 = torch.cat([e1, e2], dim=1)

    # Concept 2: [e1, e3] (shares e1 with concept 1)
    e3 = torch.zeros(d, 1, dtype=torch.float64)
    e3[2, 0] = 1.0
    v2 = torch.cat([e1, e3], dim=1)

    joint_basis, rank, s = joint_concept_subspace([v1, v2], rcond=1e-5)

    # True union dimension is span(e1, e2, e3) = 3
    assert rank == 3
    assert joint_basis.shape[1] == 3

    # Orthogonality
    gram = joint_basis.T @ joint_basis
    assert torch.allclose(gram, torch.eye(3, dtype=torch.float64), atol=1e-12)

    # Annihilation of both concept 1 and concept 2
    p = joint_basis @ joint_basis.T
    f = torch.eye(d, dtype=torch.float64) - p
    assert torch.allclose(f @ v1, torch.zeros_like(v1), atol=1e-12)
    assert torch.allclose(f @ v2, torch.zeros_like(v2), atol=1e-12)


def test_joint_concept_subspace_single_and_max_rank():
    d = 16
    v1, _ = torch.linalg.qr(torch.randn(d, 4, dtype=torch.float64))

    # Single concept with max_rank=2
    basis, rank, _ = joint_concept_subspace([v1], max_rank=2)
    assert rank == 2
    assert basis.shape == (d, 2)
    assert torch.allclose(basis.T @ basis, torch.eye(2, dtype=torch.float64), atol=1e-12)
