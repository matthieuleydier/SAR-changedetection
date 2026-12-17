# SAR-changedetection

# sar_change : candidats à inspecter entre deux passes SAR

```bash
pip install -r requirements.txt
python -m pytest
python demo.py                                   # scène synthétique
python demo.py --s0 t0.npy --s1 t1.npy --prev tm1.npy
```

## Méthode

| Couche | Test sans changement | Rôle |
|---|---|---|
| Rapport d'intensité T1/T0 | F(2L, 2L), bilatéral | partout |
| Baisse de cohérence | z de Fisher (approximation) | seulement si cohérence de référence >= 0,5 |
| Phase de fermeture | aucun (diagnostic) | humidité / mécanismes multiples, hors score |

Score = -log10(p), combinaison de Bonferroni, puis suppression des composantes
de moins de `min_area` pixels.

La référence de cohérence exige une acquisition antérieure (`s_prev`) ou une
carte fournie. Avec deux images seules, seule l'amplitude est testée.

## Limites

* Validé sur données synthétiques uniquement (speckle gaussien, pixels indépendants).
* Entrées coregistrées, aplaties, radiométriquement cohérentes ; aucun prétraitement.
* Données réelles : pixels corrélés, fournir `looks` < window² (ENL mesuré).
* `pfa` est nominale et par pixel ; les bords et trous ont moins de looks.
* Une baisse de cohérence ne dit pas sa cause (pluie, vent, activité humaine).
* Zones peu cohérentes : une perte de cohérence n'y est pas détectable.

## Pistes au-delà de la cohérence

* GLRT sur matrices de covariance (loi de Wishart), surtout en polarimétrie.
* Test omnibus et dispersion d'amplitude sur une pile temporelle longue.
* Référence de cohérence estimée sur plusieurs paires (saisonnalité, météo).
