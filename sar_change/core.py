"""Calcul cœur : fonctions pures, sans entrées/sorties ni état global.

Conventions
-----------
* Entrées : images SLC complexes 2-D, coregistrées, phase aplatie
  (terre plate et topographie retirées au préalable).
* Un pixel non fini ou exactement nul est considéré comme « sans donnée ».
* Une valeur incalculable vaut NaN en sortie, jamais 0 par défaut.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, stats

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class DetectionResult:
    """Couches produites par :func:`detect_changes` (toutes de même forme).

    Attributes
    ----------
    score : -log10 de la p-valeur combinée ; NaN hors données.
    candidates : masque binaire des pixels à inspecter.
    ratio_db : rapport d'intensité T1/T0 en dB.
    coherence : |gamma| entre T0 et T1.
    reference_coherence : |gamma| avant l'événement (NaN si inconnue).
    coherence_reliable : True là où une perte de cohérence est interprétable.
    closure : phase de fermeture en radians, ou None sans image antérieure.
    """

    score: FloatArray
    candidates: BoolArray
    ratio_db: FloatArray
    coherence: FloatArray
    reference_coherence: FloatArray
    coherence_reliable: BoolArray
    closure: FloatArray | None


def _check_images(window: int, *images: np.ndarray) -> None:
    """Valide les images et la fenêtre.

    Raises
    ------
    TypeError : si une image n'est pas complexe.
    ValueError : image vide ou non 2-D, formes différentes, fenêtre non
        entière impaire positive ou plus grande que l'image.
    """
    shape = images[0].shape
    for image in images:
        if not np.iscomplexobj(image):
            raise TypeError("les images doivent être complexes (SLC)")
        if image.ndim != 2 or image.size == 0:
            raise ValueError("les images doivent être 2-D et non vides")
        if image.shape != shape:
            raise ValueError(f"formes incompatibles : {shape} et {image.shape}")
    if not isinstance(window, (int, np.integer)) or window < 1 or window % 2 == 0:
        raise ValueError("la fenêtre doit être un entier impair positif")
    if window > min(shape):
        raise ValueError(f"fenêtre {window} plus grande que l'image {shape}")


def _valid(*images: ComplexArray) -> BoolArray:
    """Retourne le masque des pixels finis et non nuls dans toutes les images."""
    mask = np.ones(images[0].shape, dtype=bool)
    for image in images:
        mask &= np.isfinite(image) & (image != 0)
    return mask


def _window_mean(values: np.ndarray, valid: BoolArray, window: int,
                 min_valid_fraction: float = 0.5) -> np.ndarray:
    """Moyenne glissante sur les seuls pixels valides.

    Parameters
    ----------
    values : tableau réel ou complexe.
    valid : pixels à prendre en compte.
    window : côté impair de la fenêtre carrée.
    min_valid_fraction : proportion minimale de pixels valides dans la fenêtre.

    Returns
    -------
    Moyenne locale ; NaN si le centre est invalide ou la fenêtre trop trouée.
    Hors de l'image, les pixels comptent comme invalides : les coins sont donc
    NaN, et les bords ou voisinages de trous ont moins de looks que le nominal.
    """
    def box(a: np.ndarray) -> np.ndarray:
        return ndimage.uniform_filter(a, window, mode="constant", cval=0.0)

    filled = np.where(valid, values, 0)
    total = box(filled.real)
    if np.iscomplexobj(filled):
        total = total + 1j * box(filled.imag)
    fraction = box(valid.astype(float))
    keep = valid & (fraction >= min_valid_fraction - 1e-9)
    out = np.full(values.shape, np.nan, dtype=total.dtype)
    out[keep] = total[keep] / fraction[keep]
    return out


def _cross(a: ComplexArray, b: ComplexArray, window: int,
           valid: BoolArray) -> ComplexArray:
    """Cohérence complexe locale <a b*> / sqrt(<|a|²><|b|²>)."""
    a = np.where(valid, a, 0)
    b = np.where(valid, b, 0)
    num = _window_mean(a * np.conj(b), valid, window)
    den = np.sqrt(_window_mean(np.abs(a) ** 2, valid, window)
                  * _window_mean(np.abs(b) ** 2, valid, window))
    out = np.full(a.shape, np.nan + 0j)
    np.divide(num, den, out=out, where=np.isfinite(den) & (den > 0))
    return out


def complex_coherence(s0: ComplexArray, s1: ComplexArray,
                      window: int = 7) -> ComplexArray:
    """Estime la cohérence complexe sur une fenêtre glissante.

    Parameters
    ----------
    s0, s1 : images SLC coregistrées et aplaties.
    window : côté impair de la fenêtre (looks <= window²).

    Returns
    -------
    gamma complexe, |gamma| dans [0, 1] aux erreurs d'arrondi près.

    Raises
    ------
    TypeError, ValueError : voir les règles de validation des entrées.
    """
    _check_images(window, s0, s1)
    return _cross(s0, s1, window, _valid(s0, s1))


def coherence_floor(looks: float, pfa: float = 0.05) -> float:
    """Valeur de |gamma| estimée dépassée avec probabilité `pfa` si gamma = 0.

    Sous gamma = 0, |gamma_hat|² suit une loi Beta(1, L - 1), d'où
    le seuil sqrt(1 - pfa^(1 / (L - 1))).

    Raises
    ------
    ValueError : si looks <= 1 ou pfa hors de ]0, 1[.
    """
    if looks <= 1 or not 0 < pfa < 1:
        raise ValueError("il faut looks > 1 et 0 < pfa < 1")
    return float(np.sqrt(1.0 - pfa ** (1.0 / (looks - 1.0))))


def effective_looks(s: ComplexArray, window: int = 7) -> float:
    """Estime le nombre de looks effectifs d'une moyenne glissante.

    Pour une intensité multilookée de L looks, variance / moyenne² = 1 / L.
    On mesure ce rapport sur les moyennes de fenêtres complètes. Sur des SLC
    réels, les pixels voisins sont corrélés : le résultat est inférieur à
    window², et c'est lui qu'il faut passer en `looks` à
    :func:`detect_changes`.

    À appeler sur une zone **homogène** (même type de sol, même puissance) :
    toute hétérogénéité gonfle la variance et donne un résultat trop faible,
    donc des seuils prudents.

    Parameters
    ----------
    s : image SLC complexe 2-D.
    window : côté impair de la fenêtre.

    Returns
    -------
    Nombre de looks effectifs (flottant positif).

    Raises
    ------
    TypeError, ValueError : voir les règles de validation des entrées.
    ValueError : moins de 30 fenêtres complètes sans trou, ou variance nulle
        (image constante).
    """
    _check_images(window, s)
    valid = _valid(s)
    intensity = np.abs(np.where(valid, s, 0)) ** 2
    means = _window_mean(intensity, valid, window, min_valid_fraction=1.0)
    means = means[np.isfinite(means)]
    if means.size < 30:
        raise ValueError("moins de 30 fenêtres complètes sans donnée manquante")
    mean, variance = means.mean(), means.var()
    if variance <= 1e-12 * mean ** 2:
        raise ValueError("variance nulle : image constante ?")
    return float(mean ** 2 / variance)


def amplitude_change_test(s0: ComplexArray, s1: ComplexArray, window: int,
                          looks: float) -> tuple[FloatArray, FloatArray]:
    """Teste l'égalité des intensités moyennes locales.

    Sans changement, pour un speckle gaussien et des images indépendantes,
    I1/I0 suit F(2L, 2L). Avec des images cohérentes le test est conservateur.

    Returns
    -------
    (ratio_db, p_value) : test bilatéral ; NaN là où il n'y a pas de donnée.

    Raises
    ------
    ValueError : si looks <= 0 (et règles de validation des entrées).
    """
    _check_images(window, s0, s1)
    if looks <= 0:
        raise ValueError("looks doit être strictement positif")
    valid = _valid(s0, s1)
    i0 = _window_mean(np.abs(np.where(valid, s0, 0)) ** 2, valid, window)
    i1 = _window_mean(np.abs(np.where(valid, s1, 0)) ** 2, valid, window)
    ratio = np.full(s0.shape, np.nan)
    np.divide(i1, i0, out=ratio, where=np.isfinite(i0) & (i0 > 0))
    dist = stats.f(2 * looks, 2 * looks)
    p_value = np.minimum(1.0, 2 * np.minimum(dist.cdf(ratio), dist.sf(ratio)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_db = 10 * np.log10(ratio)
    return ratio_db, p_value


def coherence_drop_test(reference: FloatArray, current: FloatArray,
                        looks: float) -> FloatArray:
    """p-valeur unilatérale d'une baisse de cohérence (approximation de Fisher).

    z = (atanh(ref) - atanh(cur)) * sqrt(L), supposé ~ N(0, 1) sans changement.
    L'approximation se dégrade à basse cohérence : n'utiliser le résultat que
    là où la référence est nettement au-dessus de :func:`coherence_floor`.

    Parameters
    ----------
    reference, current : cartes de |gamma| de même forme.
    looks : nombre de looks effectifs.

    Returns
    -------
    p-valeurs ; NaN si l'une des entrées est NaN.

    Raises
    ------
    ValueError : formes différentes ou looks <= 0.
    """
    if np.shape(reference) != np.shape(current):
        raise ValueError("formes incompatibles")
    if looks <= 0:
        raise ValueError("looks doit être strictement positif")
    limit = 1 - 1e-6  # atanh(1) est infini
    z = np.arctanh(np.clip(reference, 0, limit)) - np.arctanh(np.clip(current, 0, limit))
    return stats.norm.sf(z * np.sqrt(looks))


def closure_phase(s_prev: ComplexArray, s0: ComplexArray, s1: ComplexArray,
                  window: int = 7) -> FloatArray:
    """Phase de fermeture arg(g_{p0} * g_{01} * g_{1p}), dans ]-pi, pi].

    Nulle par construction pour un pixel isolé (window = 1). Une valeur non
    nulle après multilook signale des mécanismes de diffusion qui évoluent
    différemment (ex. humidité du sol). Elle est du bruit à basse cohérence.

    Raises
    ------
    TypeError, ValueError : voir les règles de validation des entrées.
    """
    _check_images(window, s_prev, s0, s1)
    valid = _valid(s_prev, s0, s1)
    triplet = (_cross(s_prev, s0, window, valid)
               * _cross(s0, s1, window, valid)
               * _cross(s1, s_prev, window, valid))
    return np.angle(triplet)


def _remove_small(mask: BoolArray, min_area: int) -> BoolArray:
    """Supprime les composantes connexes de moins de `min_area` pixels."""
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (sizes >= min_area)[labels] & mask


def detect_changes(s0: ComplexArray, s1: ComplexArray, *,
                   s_prev: ComplexArray | None = None,
                   reference_coherence: FloatArray | None = None,
                   window: int = 7, looks: float | None = None,
                   pfa: float = 1e-4, min_reference: float = 0.5,
                   min_area: int = 10) -> DetectionResult:
    """Combine changement d'amplitude et perte de cohérence.

    Le test d'amplitude s'applique partout. Le test de cohérence ne s'applique
    que si la cohérence de référence dépasse `min_reference` et le plancher
    statistique. Combinaison de Bonferroni : p = min(1, n * min(p_i)), où n est
    le nombre de tests disponibles sur le pixel.

    Parameters
    ----------
    s0, s1 : images avant (T0) et après (T1).
    s_prev : acquisition antérieure à T0, qui fournit la cohérence de référence
        |gamma(s_prev, s0)| et la phase de fermeture.
    reference_coherence : carte de référence fournie directement (exclusive de
        `s_prev`). Sans l'une ni l'autre, seule l'amplitude est testée.
    window : côté impair de la fenêtre d'estimation.
    looks : looks effectifs ; par défaut window². Sur données réelles les
        pixels sont corrélés : fournir une valeur plus faible.
    pfa : probabilité de fausse alarme visée par pixel (nominale).
    min_reference : cohérence de référence minimale exploitable.
    min_area : surface minimale d'un candidat, en pixels.

    Raises
    ------
    TypeError : images non complexes.
    ValueError : formes, fenêtre ou paramètres invalides, ou les deux sources
        de référence fournies à la fois.
    """
    _check_images(window, s0, s1, *([] if s_prev is None else [s_prev]))
    looks = float(window ** 2) if looks is None else float(looks)
    if not 0 < pfa < 1 or looks <= 1 or min_area < 1:
        raise ValueError("il faut 0 < pfa < 1, looks > 1 et min_area >= 1")
    if s_prev is not None and reference_coherence is not None:
        raise ValueError("fournir s_prev ou reference_coherence, pas les deux")

    ratio_db, p_amp = amplitude_change_test(s0, s1, window, looks)
    coherence = np.abs(complex_coherence(s0, s1, window))

    closure = None
    reference = np.full(s0.shape, np.nan)
    if s_prev is not None:
        reference = np.abs(complex_coherence(s_prev, s0, window))
        closure = closure_phase(s_prev, s0, s1, window)
    elif reference_coherence is not None:
        if np.shape(reference_coherence) != s0.shape:
            raise ValueError("reference_coherence : forme incompatible")
        reference = np.asarray(reference_coherence, dtype=float)

    threshold = max(min_reference, coherence_floor(looks))
    reliable = (reference >= threshold) & np.isfinite(coherence)
    p_coh = np.where(reliable, coherence_drop_test(reference, coherence, looks), 1.0)

    n_tests = 1 + reliable.astype(int)
    p_value = np.minimum(1.0, n_tests * np.fmin(p_amp, p_coh))
    p_value[~np.isfinite(p_amp)] = np.nan
    score = -np.log10(np.maximum(p_value, 1e-300))
    candidates = _remove_small(np.nan_to_num(score) > -np.log10(pfa), min_area)

    return DetectionResult(score, candidates, ratio_db, coherence, reference,
                           reliable, closure)
