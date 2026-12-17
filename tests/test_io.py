"""Tests du chargement de piles SLC depuis des fichiers .npy."""

import numpy as np
import pytest

from sar_change.io import load_complex_stack


def _save(path, array, **kwargs):
    """Écrit un tableau .npy et retourne son chemin."""
    np.save(path, array, **kwargs)
    return path


def test_load_default_axis(tmp_path):
    """Pile (T, H, W) chargée telle quelle, type complexe conservé."""
    data = (np.arange(3 * 8 * 10) * (1 + 1j)).reshape(3, 8, 10).astype(np.complex64)
    out = load_complex_stack(_save(tmp_path / "a.npy", data))
    assert out.shape == (3, 8, 10) and out.dtype == np.complex64
    np.testing.assert_array_equal(out, data)


def test_load_time_axis_last(tmp_path):
    """Pile (H, W, T) réordonnée en (T, H, W)."""
    data = np.ones((8, 10, 4), dtype=complex)
    data[..., 2] = 2
    out = load_complex_stack(_save(tmp_path / "a.npy", data), time_axis=-1)
    assert out.shape == (4, 8, 10)
    assert (out[2] == 2).all()


def test_two_dimensional_file_becomes_single_date(tmp_path):
    """Une image 2-D est acceptée comme pile d'une seule date."""
    out = load_complex_stack(_save(tmp_path / "a.npy", np.ones((8, 10), dtype=complex)))
    assert out.shape == (1, 8, 10)


@pytest.mark.parametrize("array", [np.ones((2, 8, 8)), np.ones((2, 8, 8), dtype=int)])
def test_real_data_rejected(tmp_path, array):
    """Des données réelles ne sont pas des SLC."""
    with pytest.raises(TypeError):
        load_complex_stack(_save(tmp_path / "a.npy", array))


@pytest.mark.parametrize("shape", [(5,), (2, 2, 2, 2), (0, 8, 8)])
def test_bad_shapes(tmp_path, shape):
    """Dimensions inattendues ou pile vide."""
    with pytest.raises(ValueError):
        load_complex_stack(_save(tmp_path / "a.npy", np.ones(shape, dtype=complex)))


def test_bad_time_axis(tmp_path):
    """Axe du temps hors limites."""
    path = _save(tmp_path / "a.npy", np.ones((2, 8, 8), dtype=complex))
    with pytest.raises(ValueError):
        load_complex_stack(path, time_axis=3)


def test_missing_file(tmp_path):
    """Fichier absent."""
    with pytest.raises(FileNotFoundError):
        load_complex_stack(tmp_path / "absent.npy")


def test_pickled_object_rejected(tmp_path):
    """Un tableau d'objets (pickle) n'est jamais chargé."""
    path = _save(tmp_path / "a.npy", np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        load_complex_stack(path)
