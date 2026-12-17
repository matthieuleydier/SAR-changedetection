"""Tests : cas nominal, faible SNR, cas limites et calibration."""

import numpy as np
import pytest

from sar_change import (closure_phase, coherence_floor, complex_coherence,
                        detect_changes, make_scene)


def _recall(result, mask):
    """Fraction d'une zone de vérité signalée comme candidate."""
    return result.candidates[mask].mean()


def test_nominal():
    """Véhicule et sol remué détectés, végétation ignorée, peu de fausses alarmes."""
    sc = make_scene()
    r = detect_changes(sc.s0, sc.s1, s_prev=sc.s_prev)
    assert _recall(r, sc.truth["vehicule"]) > 0.9
    assert _recall(r, sc.truth["sol_remue"]) > 0.5
    assert _recall(r, sc.truth["vegetation"]) < 0.05
    near = np.zeros_like(r.candidates)
    for m in sc.truth.values():
        rows, cols = np.nonzero(m)
        near[rows.min() - 4:rows.max() + 5, cols.min() - 4:cols.max() + 5] = True
    assert r.candidates[~near].mean() < 0.01


def test_two_images_only():
    """Sans référence : l'amplitude fonctionne, la perte de cohérence seule non."""
    sc = make_scene()
    r = detect_changes(sc.s0, sc.s1)
    assert _recall(r, sc.truth["vehicule"]) > 0.9
    assert _recall(r, sc.truth["sol_remue"]) < 0.05
    assert not r.coherence_reliable.any() and r.closure is None


@pytest.mark.parametrize("seed", range(3))
def test_no_change_false_alarms(seed):
    """Sans changement, presque aucun candidat."""
    sc = make_scene(seed=seed, changes=False)
    assert detect_changes(sc.s0, sc.s1, s_prev=sc.s_prev).candidates.mean() < 0.005


def test_low_snr():
    """À 0 dB : pas de fausses alarmes massives et zones fiables réduites."""
    clean = make_scene(changes=False)
    noisy = make_scene(changes=False, snr_db=0)
    a = detect_changes(clean.s0, clean.s1, s_prev=clean.s_prev)
    b = detect_changes(noisy.s0, noisy.s1, s_prev=noisy.s_prev)
    assert b.candidates.mean() < 0.005
    assert b.coherence_reliable.mean() < 0.5 * a.coherence_reliable.mean()


@pytest.mark.parametrize("window", [0, 4, 201])
def test_bad_window(window):
    """Fenêtre nulle, paire ou trop grande."""
    sc = make_scene()
    with pytest.raises(ValueError):
        detect_changes(sc.s0, sc.s1, window=window)


def test_bad_inputs():
    """Images vides, formes différentes, images réelles."""
    empty = np.empty((0, 0), dtype=complex)
    ok = np.ones((16, 16), dtype=complex)
    with pytest.raises(ValueError):
        detect_changes(empty, empty)
    with pytest.raises(ValueError):
        detect_changes(ok, np.ones((16, 17), dtype=complex))
    with pytest.raises(TypeError):
        detect_changes(ok.real, ok.real)


@pytest.mark.parametrize("fill", [0, np.nan])
def test_no_data(fill):
    """Une image entièrement sans donnée donne NaN et aucun candidat."""
    img = np.full((32, 32), fill, dtype=complex)
    r = detect_changes(img, img)
    assert np.isnan(r.score).all() and not r.candidates.any()


def test_nan_hole_does_not_spread():
    """Un trou reste NaN sans contaminer le reste."""
    sc = make_scene()
    s1 = sc.s1.copy()
    s1[50:60, 50:60] = np.nan
    r = detect_changes(sc.s0, s1, s_prev=sc.s_prev)
    assert np.isnan(r.score[50:60, 50:60]).all()
    full = detect_changes(sc.s0, sc.s1, s_prev=sc.s_prev)
    np.testing.assert_array_equal(np.isnan(r.score[:45]), np.isnan(full.score[:45]))
    assert not r.candidates[50:60, 50:60].any()


def test_identical_images():
    """Cohérence unité pour deux images identiques."""
    s = make_scene().s0
    np.testing.assert_allclose(np.abs(complex_coherence(s, s))[3:-3, 3:-3], 1.0)


def test_coherence_floor_matches_simulation():
    """Le seuil théorique à gamma = 0 est vérifié par tirage aléatoire."""
    rng = np.random.default_rng(1)
    a, b = (rng.standard_normal((2, 20000, 25)) + 1j * rng.standard_normal((2, 20000, 25)))
    g = np.abs((a * b.conj()).sum(1)) / np.sqrt((abs(a) ** 2).sum(1) * (abs(b) ** 2).sum(1))
    assert abs((g > coherence_floor(25, 0.05)).mean() - 0.05) < 0.006


def test_closure_zero_without_multilook():
    """La fermeture d'un pixel isolé est identiquement nulle."""
    sc = make_scene()
    np.testing.assert_allclose(closure_phase(sc.s_prev, sc.s0, sc.s1, window=1), 0, atol=1e-12)


def _speckle(seed, shape, sigma=0.0):
    """Speckle gaussien complexe, éventuellement corrélé spatialement."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    if sigma:
        z = ndimage.gaussian_filter(z.real, sigma) + 1j * ndimage.gaussian_filter(z.imag, sigma)
    return z


def test_effective_looks_independent_speckle():
    """Speckle indépendant : looks effectifs proches de window²."""
    from sar_change import effective_looks
    assert effective_looks(_speckle(0, (240, 240)), window=7) == pytest.approx(49, rel=0.15)


def test_effective_looks_correlated_speckle_is_lower():
    """Speckle corrélé : bien moins de looks effectifs que window²."""
    from sar_change import effective_looks
    assert effective_looks(_speckle(0, (240, 240), sigma=1.0), window=7) < 0.5 * 49


def test_effective_looks_heterogeneous_is_conservative():
    """Une scène hétérogène donne moins de looks qu'une scène homogène."""
    from sar_change import effective_looks
    s = _speckle(0, (240, 240))
    t = s.copy()
    t[:, 120:] *= 4
    assert effective_looks(t, window=7) < effective_looks(s, window=7)


@pytest.mark.parametrize("image", [np.ones((32, 32), dtype=complex),
                                   np.full((32, 32), np.nan, dtype=complex),
                                   np.empty((0, 0), dtype=complex)])
def test_effective_looks_degenerate_inputs(image):
    """Variance nulle, aucune donnée ou image vide : erreur explicite."""
    from sar_change import effective_looks
    with pytest.raises(ValueError):
        effective_looks(image, window=7)


def test_complex64_input_supported():
    """Les SLC en complex64 (cas réel) passent par toute la chaîne."""
    sc = make_scene()
    r = detect_changes(sc.s0.astype(np.complex64), sc.s1.astype(np.complex64),
                       s_prev=sc.s_prev.astype(np.complex64))
    assert r.candidates[sc.truth["vehicule"]].mean() > 0.9
