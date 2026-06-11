import torch

from muon_superposition.spectral import exact_polar_factor, newton_schulz_orthogonalize, svd_entropy


def test_exact_polar_factor_has_unit_singular_values_for_full_rank_matrix():
    matrix = torch.randn(8, 4)
    polar = exact_polar_factor(matrix)
    values = torch.linalg.svdvals(polar)
    assert torch.allclose(values, torch.ones_like(values), atol=1e-5)


def test_newton_schulz_preserves_shape():
    matrix = torch.randn(4, 8)
    update = newton_schulz_orthogonalize(matrix, steps=2)
    assert update.shape == matrix.shape


def test_svd_entropy_outputs_expected_keys():
    metrics = svd_entropy(torch.randn(5, 3))
    assert "effective_rank" in metrics
    assert metrics["effective_rank"] > 0

