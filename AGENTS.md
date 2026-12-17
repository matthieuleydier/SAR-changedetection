# Règles pour les agents (Claude Code et autres)

Ces règles s'appliquent à toute modification de ce dépôt.

## 1. Tester avant d'ajouter une fonctionnalité

- Écrire les tests unitaires d'une fonctionnalité **avant** ou **en même temps** que son code, jamais après coup.
- Une fonctionnalité n'est ajoutée que si `python -m pytest` passe en entier.
- Couvrir au minimum : cas nominal, entrées invalides (formes, NaN, fenêtre incorrecte), et cas limite.
- Une correction de bug s'accompagne d'un test qui échouait avant la correction.

## 2. Travailler sur une branche, jamais directement sur `main`

- Chaque changement est fait sur une branche dédiée, nommée selon son contenu (ex. `ajout-test-cohérence`).
- Ne jamais pousser sur `main` ni fusionner une branche.
- La fusion (merge request) n'est faite que par l'utilisateur, après relecture.
- Après avoir poussé une branche, indiquer son nom et un résumé des changements, puis attendre la validation.

## 3. Conventions du projet

- Fonctions pures et typées, sans effet de bord caché.
- Docstring pour chaque fonction publique (format numpy : paramètres, retour, exceptions).
- Les données synthétiques restent séparées du calcul cœur (`synth.py` contre `core.py`).
- Messages de commit en français, avec les lignes d'attribution demandées par la session.
