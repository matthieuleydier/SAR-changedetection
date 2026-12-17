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

## Données réelles

```python
from sar_change import load_complex_stack, effective_looks, detect_changes

stack = load_complex_stack("scene.npy", time_axis=0)    # (T, H, W) complexe
looks = effective_looks(stack[0, r0:r1, c0:c1], window=7)  # zone homogène
result = detect_changes(stack[1], stack[2], s_prev=stack[0], looks=looks)
```

`effective_looks` corrige l'hypothèse de pixels indépendants : sur de vrais SLC
le résultat est inférieur à `window²`, et les seuils en dépendent.
