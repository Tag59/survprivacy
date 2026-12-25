# Plan M1 (validé)

Rédigé et validé le 2026-12-25 : V en principal, P en comparaison, B mesuré à part.

## But

Première attaque : à partir d'un modèle de Cox et de la fiche d'un patient (covariables,
durée, statut), décider s'il était dans l'entraînement. M1 donne un score par patient, le
TPR à 1 % et 0,1 % de FPR, séparément pour décédés et censurés, et une première figure.

## Modèle de menace

L'attaquant connaît la fiche complète de la cible et cherche seulement son appartenance.
Deux niveaux d'accès, toujours rapportés séparément :

- **Modèle complet** : coefficients et risque de base tel qu'il est enregistré.
- **Modèle lissé** : scores de risque et courbe de base lissée, sans les dates exactes.

Il dispose d'une population de référence issue de la même distribution, sans membre.

## Choix du signal

Avec `eta` le score de risque, `d` l'indicateur de décès et `H0` le risque cumulé de base :

| Signal | Définition | Décédés | Censurés |
|---|---|---|---|
| **P**, vraisemblance partielle | `d * (eta - log somme des exp(eta) à risque)` | oui | toujours 0 |
| **V**, vraisemblance complète lissée | `d * (log h0(t) + eta) - H0(t) * exp(eta)` | oui | oui |
| **B**, dates du risque de base | la durée du patient figure-t-elle dans le modèle ? | oui | oui |

### Essai préalable

Essai jetable, hors du dépôt : 200 patients en entraînement, 6 000 non-membres, durées en
jours entiers, pénalité 0,01, moyenne ± écart-type sur 20 graines. Ces chiffres guident le
choix ; ils seront remesurés par le code de M1 avant toute publication.

TPR à 1 % de FPR :

| Cohorte | P, décédés | V, décédés | P, censurés | V, censurés |
|---|---|---|---|---|
| 10 gènes, 60 % censurés | 0,006 ± 0,009 | 0,010 ± 0,011 | 0 | 0,003 ± 0,008 |
| 100 gènes, 60 % censurés | 0,000 ± 0,000 | 0,052 ± 0,026 | 0 | 0,007 ± 0,011 |
| 100 gènes, 86 % censurés | 0,030 ± 0,067 | 0,161 ± 0,090 | 0 | 0,003 ± 0,006 |

Signal B, mêmes cohortes (sa réponse est oui ou non, donc un seul point) :

| Cohorte | Décédés, TPR | Décédés, FPR | Censurés, TPR | Censurés, FPR |
|---|---|---|---|---|
| 100 gènes, 60 % censurés | 1 | 0,046 ± 0,005 | 1 | 0,087 ± 0,005 |
| 100 gènes, 86 % censurés | 1 | 0,041 ± 0,009 | 1 | 0,212 ± 0,010 |

Ce que l'essai suggère :

1. **V bat P** pour les décédés dès que le modèle surapprend. Sinon, les deux ne font pas
   mieux que le hasard.
2. **Par V, les décédés fuient et presque pas les censurés.** L'écart est net, sur des
   données synthétiques.
3. **B retrouve tous les membres, même sans surapprentissage.** Avec lifelines, tout membre
   a sa durée dans le modèle ; les fausses alertes sont des coïncidences de dates. Un
   non-membre dont la durée est absente est donc exclu avec certitude.

## Approches

| Approche | Avantage | Inconvénient |
|---|---|---|
| 1. P seul, comme dans le brief | Le plus simple | Aveugle aux censurés, la majorité des patients |
| **2. V en principal, P en comparaison, B à part (recommandée)** | Couvre tous les patients, sépare deux fuites de nature différente | Un choix de lissage à documenter |
| 3. Un seul score mêlant V et B | Attaque la plus forte | Masque la cause, donc la parade |

Avec l'approche 2, la contribution à la vraisemblance reste le cœur de l'adaptation ; elle
passe de la forme partielle à la forme complète.

## Étapes

Un commit par étape, tests d'abord.

1. **Accès au risque de base.** `CoxPH` expose ses dates et ses sauts. Option de durées en
   jours entiers dans le générateur, désactivée par défaut : le résultat M0 ne bouge pas.
2. **Signaux.** `attacks/signals.py` : P, V et B, avec population de référence explicite.
3. **Mesure.** `attacks/evaluation.py` : TPR à FPR fixé, par statut. Le nombre de
   non-membres est toujours rendu ; sous 1/FPR, le résultat est « non mesurable ».
4. **Score par patient.** Pour un modèle donné : la part des non-membres de même statut
   ayant un signal au moins aussi fort. Proche de 0, le patient ressort.
5. **Stabilité par patient.** Cohorte fixe de 400 patients, 100 découpes en deux moitiés :
   fréquence à laquelle chacun est signalé quand il est membre, puis quand il ne l'est pas.
6. **Expérience et figure.** 20 graines, sans et avec surapprentissage (10 et 100 gènes),
   censure de 60 % et 86 %. Figure TPR/FPR en échelle log, décédés et censurés séparés,
   avec dispersion. `verify.sh` exigera que chaque figure ait son fichier de résultats.
7. **Documentation.** `docs/method.md` (menace, signaux, lissage, limites), README, journal.

## Critères d'acceptation

- La somme des P sur l'entraînement redonne la log-vraisemblance de lifelines.
- **Contrôle négatif :** face à un modèle entraîné sur d'autres patients, le TPR reste au
  niveau du FPR, au bruit près, pour les trois signaux.
- **Contrôle positif :** avec 100 gènes, V dépasse nettement le hasard chez les décédés.
- Le FPR réalisé ne dépasse jamais le FPR demandé.
- `verify.sh` et la CI passent, les tests durent moins de 2 minutes sur CPU.

## Limites à écrire dans la documentation

- Données synthétiques : aucune conclusion sur de vrais patients avant M2.
- Le seuil est commun à tous les patients. Le calibrage patient par patient, c'est LiRA.
- Le FPR de B dépend de la taille d'entraînement, de l'étendue du suivi et de la précision
  des dates.
- B est constaté sur lifelines ; les autres bibliothèques restent à vérifier.

## Hors périmètre

LiRA, DeepSurv, TCGA (M2), sous-groupes (M3), parades (M4). Une parade contre B paraît
simple, publier une courbe de base sur une grille grossière : elle sera chiffrée en M4.

## Actions qui demanderont ton accord

Ouvrir la pull request de M1, puis la fusionner.
