"""Chargement de données SLC réelles (fichiers .npy), séparé du calcul cœur."""

from __future__ import annotations

from os import PathLike

import numpy as np
from numpy.typing import NDArray


def load_complex_stack(path: str | PathLike[str], time_axis: int = 0) -> NDArray[np.complexfloating]:
    """Charge une pile d'images SLC complexes depuis un fichier .npy.

    Le fichier est mappé en mémoire (lecture seule) pour ne pas copier les
    gros volumes. Les tableaux d'objets (pickle) ne sont jamais chargés.

    Parameters
    ----------
    path : chemin d'un fichier .npy contenant un tableau complexe 2-D (une
        date) ou 3-D (une pile).
    time_axis : axe du temps dans un tableau 3-D (0 pour (T, H, W), -1 pour
        (H, W, T)). Ignoré pour un tableau 2-D.

    Returns
    -------
    Vue en lecture seule de forme (T, H, W) et de type complexe d'origine
    (ex. complex64), le temps en premier.

    Raises
    ------
    FileNotFoundError : fichier absent.
    TypeError : données non complexes.
    ValueError : fichier non .npy, tableau d'objets, dimension autre que 2 ou
        3, tableau vide, ou `time_axis` hors limites.
    """
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(data, np.ndarray):
        raise ValueError("le fichier doit contenir un seul tableau .npy")
    if not np.iscomplexobj(data):
        raise TypeError(f"données non complexes (dtype {data.dtype}) : un SLC est attendu")
    if data.size == 0:
        raise ValueError("tableau vide")
    if data.ndim == 2:
        return np.asarray(data)[np.newaxis]
    if data.ndim != 3:
        raise ValueError(f"2 ou 3 dimensions attendues, {data.ndim} trouvées")
    if not -3 <= time_axis <= 2:
        raise ValueError(f"time_axis {time_axis} hors limites pour un tableau 3-D")
    return np.moveaxis(np.asarray(data), time_axis, 0)
