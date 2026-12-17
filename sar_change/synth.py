"""Scène synthétique, séparée du calcul cœur."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# (nom, cohérence, intensité moyenne)
_CLASSES = {"sol": (0.7, 1.0), "route": (0.85, 0.3),
            "urbain": (0.95, 5.0), "vegetation": (0.15, 1.5)}


@dataclass(frozen=True)
class Scene:
    """Trois acquisitions simulées et leur vérité terrain.

    Attributes
    ----------
    s_prev, s0, s1 : images complexes à T-1, T0 et T1.
    truth : masques des changements injectés entre T0 et T1.
    zones : masques des classes d'occupation du sol.
    """

    s_prev: NDArray[np.complex128]
    s0: NDArray[np.complex128]
    s1: NDArray[np.complex128]
    truth: dict[str, NDArray[np.bool_]]
    zones: dict[str, NDArray[np.bool_]]


def _speckle(rng: np.random.Generator, shape: tuple[int, int]) -> NDArray[np.complex128]:
    """Bruit gaussien complexe circulaire de puissance moyenne 1."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def make_scene(size: int = 192, seed: int = 0, snr_db: float = 20.0,
               changes: bool = True) -> Scene:
    """Simule route, sol, ville et végétation avec trois changements.

    Modèle : s_k = sqrt(I) * (sqrt(g) * commun + sqrt(1 - g) * propre_k),
    donc la cohérence théorique entre deux dates vaut g (avant bruit).
    La phase de fermeture théorique est nulle.

    Changements à T1 : un « véhicule » sur la route (+10 dB), un sol remué
    (perte de cohérence seule), et le même remaniement dans la végétation
    (quasi indétectable, contrôle négatif).

    Parameters
    ----------
    size : côté de l'image, au moins 96.
    seed : graine du générateur.
    snr_db : rapport signal/bruit thermique, relatif à une intensité de 1.
    changes : False pour une scène sans aucun changement.

    Raises
    ------
    ValueError : si size < 96.
    """
    if size < 96:
        raise ValueError("size doit être >= 96")
    rng = np.random.default_rng(seed)
    shape = (size, size)
    k = size / 192

    def box(r0: int, r1: int, c0: int, c1: int) -> NDArray[np.bool_]:
        mask = np.zeros(shape, dtype=bool)
        mask[int(r0 * k):int(r1 * k), int(c0 * k):int(c1 * k)] = True
        return mask

    zones = {"route": box(84, 108, 0, 192), "urbain": box(8, 70, 112, 184),
             "vegetation": box(120, 192, 0, 100)}
    zones["sol"] = ~(zones["route"] | zones["urbain"] | zones["vegetation"])
    truth = {"vehicule": box(91, 101, 40, 50), "sol_remue": box(30, 52, 30, 52),
             "vegetation": box(145, 167, 30, 52)}

    gamma = np.zeros(shape)
    power = np.zeros(shape)
    for name, mask in zones.items():
        gamma[mask], power[mask] = _CLASSES[name]

    common = _speckle(rng, shape)
    images = [np.sqrt(power) * (np.sqrt(gamma) * common
                                + np.sqrt(1 - gamma) * _speckle(rng, shape))
              for _ in range(3)]
    if changes:
        for name, gain_db in (("vehicule", 10.0), ("sol_remue", 0.0), ("vegetation", 0.0)):
            m = truth[name]
            fresh = np.sqrt(power * 10 ** (gain_db / 10)) * _speckle(rng, shape)
            images[2][m] = fresh[m]
    noise = 10 ** (-snr_db / 20)
    s_prev, s0, s1 = (im + noise * _speckle(rng, shape) for im in images)
    return Scene(s_prev, s0, s1, truth, zones)
