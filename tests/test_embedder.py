"""Tests del extractor de apariencia (con pesos aleatorios: no requiere descargar nada)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.appearance.embedder import AppearanceEmbedder  # noqa: E402


@pytest.fixture(scope="module")
def embedder():
    torch.manual_seed(0)
    return AppearanceEmbedder(pretrained=False, device="cpu")


def imagen(seed=0):
    return (np.random.default_rng(seed).random((240, 320, 3)) * 255).astype(np.uint8)


def test_dimension_y_norma(embedder):
    feats = embedder(imagen(), [[10, 10, 60, 130], [100, 20, 150, 200]])
    assert feats.shape == (2, 512)
    np.testing.assert_allclose(np.linalg.norm(feats, axis=1), 1.0, rtol=1e-5)


def test_misma_caja_mismo_embedding(embedder):
    feats = embedder(imagen(), [[10, 10, 60, 130], [10, 10, 60, 130]])
    np.testing.assert_allclose(feats[0], feats[1], atol=1e-5)


def test_sin_cajas(embedder):
    assert embedder(imagen(), np.empty((0, 4))).shape == (0, 512)


def test_caja_fuera_de_la_imagen_no_falla(embedder):
    feats = embedder(imagen(), [[-50, -50, -10, -10], [300, 200, 400, 300]])
    assert feats.shape == (2, 512) and np.all(np.isfinite(feats))
