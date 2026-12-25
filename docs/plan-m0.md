# Plan M0 (validé)

Rédigé et validé le 2026-12-25, avec les trois écarts et le nom `survprivacy`.

## But

À la fin de M0, quelqu'un sans GPU clone le dépôt, l'installe, lance `pytest`, et
obtient en moins de 2 minutes un modèle de Cox entraîné sur une cohorte synthétique,
avec un c-index accompagné de sa variance. M0 ne contient aucune attaque.

## Approches

| Approche | Avantage | Inconvénient |
|---|---|---|
| **A. lifelines, PyTorch à partir de M2 (recommandée)** | Installation légère, licence MIT, CI rapide | Forêt de survie à traiter plus tard |
| B. scikit-survival | Cox et forêt dans une seule bibliothèque | GPL-3.0, à concilier avec une diffusion en Apache-2.0 |
| C. Cox réécrit en PyTorch dès M0 | GPU et DeepSurv préparés | Référence à valider nous-mêmes, installation lourde |

Avec A, PyTorch devient un extra `[deep]` quand DeepSurv arrive. Sous Linux, le paquet
`torch` par défaut de PyPI tire les bibliothèques CUDA, inutiles à un contributeur
sans GPU. La forêt de survie pourra passer par un extra optionnel : à trancher en M2.

## Étapes

Chaque étape correspond à un commit, tests écrits d'abord.

1. **Vérification.** `scripts/verify.sh` et `.gitignore` (`data/`, `reports/`, `.venv/`).
   Les contrôles sont testés sur des cas qui doivent échouer : un faux code-barres
   TCGA, un CSV suivi par Git, un résultat à 1 graine, une moyenne fausse.
2. **Squelette.** `pyproject.toml`, `LICENSE` Apache-2.0, paquet, ruff, `.venv` dédié.
3. **Cohorte synthétique.** `data/synthetic.py` : un générateur, pas un fichier.
   - Temps de Weibull à risques proportionnels, coefficients connus, censure réglable.
   - Covariables : âge, stade, sous-type, quelques gènes corrélés.
   - Un sous-groupe rare, pour préparer M3.
   - Sortie : un objet `Cohort` (covariables, durée, événement, identifiants, groupes).
4. **Découpe.** Objet `Split` explicite, qui refuse tout patient présent des deux côtés.
   M2 le réutilisera pour les modèles fantômes.
5. **Modèle.** Interface `SurvivalModel` (`fit`, `predict_risk`) et `CoxPH` sur
   lifelines, avec pénalisation réglable. M1 ajoutera le risque cumulé.
6. **Mesure.** `python -m survprivacy.benchmark` : c-index d'entraînement et de test sur
   10 graines, qui changent à la fois la cohorte et la découpe. Résultat dans
   `results/m0_coxph_synthetic.json`.
7. **Documentation et CI.** README (but, cadre éthique, démarrage, limites),
   `CONTRIBUTING.md`, `docs/journal.md`. GitHub Actions sur Python 3.11 et 3.12, CPU.

## Critères d'acceptation

- `scripts/verify.sh` passe en local et en CI ; `pytest` dure moins de 2 minutes.
- Sur une grande cohorte (n = 5 000), Cox retrouve les coefficients connus, à une
  tolérance fixée dans le test.
- Le c-index de test moyen dépasse nettement 0,5 et ne dépasse pas, au bruit près,
  celui du vrai score de risque (l'oracle). Un dépassement signalerait une fuite.
- Le tableau du README donne moyenne, écart-type et nombre de graines.

## Écarts proposés par rapport au brief

- **`pip install -e ".[dev]"`** au lieu de `pip install -e .` : sinon pytest devrait
  être une dépendance de tous les utilisateurs.
- **Cohorte livrée sous forme de générateur**, pas de CSV. La règle devient simple à
  contrôler (aucun fichier de données dans le dépôt) et les graines peuvent varier.
- **PyTorch absent de M0** : rien ne l'utilise avant DeepSurv.

## Hors périmètre de M0

Attaques, TCGA, DeepSurv, GPU, rapport PDF. Le GPU est déjà vérifié sur cette machine.

## Actions qui demanderont ton accord

- Créer le dépôt GitHub et pousser la branche, indispensable pour voir la CI passer.
- Fusionner dans `main`.
