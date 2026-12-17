"""Démo : détection sur la scène synthétique, figure et métriques."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sar_change import detect_changes, make_scene


def main() -> None:
    """Exécute la détection (synthétique ou fichiers .npy) et écrit la figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s0", help="SLC T0 (.npy complexe)")
    parser.add_argument("--s1", help="SLC T1 (.npy complexe)")
    parser.add_argument("--prev", help="SLC antérieure (.npy), optionnelle")
    parser.add_argument("--out", default="candidats.png")
    args = parser.parse_args()
    if bool(args.s0) != bool(args.s1) or (args.prev and not args.s0):
        parser.error("--s0 et --s1 vont ensemble ; --prev les requiert")

    scene = None
    if args.s0:
        s0, s1 = np.load(args.s0), np.load(args.s1)
        prev = np.load(args.prev) if args.prev else None
    else:
        scene = make_scene()
        s0, s1, prev = scene.s0, scene.s1, scene.s_prev
    r = detect_changes(s0, s1, s_prev=prev)

    panels = [("Intensité T0 (dB)", 20 * np.log10(np.abs(s0) + 1e-6), "gray", -20, 12),
              ("Rapport T1/T0 (dB)", r.ratio_db, "RdBu_r", -8, 8),
              ("Cohérence de référence", r.reference_coherence, "viridis", 0, 1),
              ("Cohérence T0-T1", r.coherence, "viridis", 0, 1),
              ("Score -log10(p)", r.score, "magma", 0, 12),
              ("Candidats", r.candidates, "gray", 0, 1)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for ax, (title, data, cmap, lo, hi) in zip(axes.ravel(), panels):
        fig.colorbar(ax.imshow(data, cmap=cmap, vmin=lo, vmax=hi), ax=ax, shrink=0.8)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(args.out, dpi=130)

    print(f"candidats : {r.candidates.sum()} pixels")
    if scene:
        for name, m in scene.truth.items():
            print(f"  {name:11s} détecté à {100 * r.candidates[m].mean():.0f} %")


if __name__ == "__main__":
    main()
