# Journal de travail

## 2026-12-25 : cadrage et M0

**Environnement.** ROCm 7.2.1, PyTorch 2.9.1, RX 7800 XT visible sous WSL2, à condition
que `HSA_ENABLE_DXG_DETECTION=1` soit défini. M0 tourne sur CPU dans un `.venv` dédié.

**Décisions.**
- Nom `survprivacy`, car `survaudit` est pris sur PyPI.
- lifelines comme base : licence MIT, alors que scikit-survival est en GPL-3.0.
- PyTorch n'arrive qu'en M2, avec DeepSurv.
- Cohorte synthétique générée par le code, sans fichier.

**Problème rencontré.** Sur 300 graines à n = 150, l'ajustement de Cox a échoué 2 fois.
Le sous-type rare était absent de l'entraînement, d'où une colonne constante. Une telle
variable reçoit maintenant un coefficient nul. À retenir pour M2 : les modèles fantômes
s'entraînent sur des sous-ensembles et rencontreront ce cas avec TCGA.

**Limite connue.** Sur ces mêmes 300 graines, lifelines a signalé 4 fois une convergence
insuffisante, avec 1 à 4 patients du sous-type rare en entraînement. L'avertissement reste
visible. Aucun cas à n = 400 sur 300 graines.

**À trancher au début de M1.** Le signal par patient : la contribution à la vraisemblance
partielle est nulle pour tout patient censuré (voir CLAUDE.md).

## 2026-12-25 : M1, attaque par seuil

**Décision.** Signal principal V (vraisemblance complète, risque de base lissé), P en
comparaison, B (dates enregistrées) mesuré à part. Détails dans `docs/method.md`.

**Ce qui ressort, sur données synthétiques.**
- B retrouve tous les membres, sans surapprentissage. C'est la fuite la plus grave, et sans
  doute la moins chère à corriger.
- V expose une minorité de décédés, de façon répétée, et presque aucun censuré.
- Avec 100 gènes et 60 % de censure, P passe sous le hasard à faible FPR. Hypothèse non
  vérifiée : le surapprentissage resserre les scores des membres, donc les extrêmes sont
  des non-membres.

**Choix fixé d'avance.** 5 intervalles de lissage, sans réglage après coup. Sensibilité à
étudier.

**À lire avant toute annonce de nouveauté.** Les travaux listés dans CLAUDE.md.

**Pour M2.** LiRA calibrera le seuil patient par patient. Vérifier aussi si scikit-survival
et les autres bibliothèques stockent les dates exactes.
