# Plan M2 (validé)

Rédigé et validé le 2026-12-27 : R en score principal, V en comparaison, trois pull requests.

## But

Passer d'un seuil commun à une attaque calibrée patient par patient (LiRA, Carlini et al.),
puis mesurer Cox et DeepSurv sur de vrais patients (TCGA-BRCA, accès ouvert).

## Découpage

Trois pull requests, chacune vérifiée avant la suivante :

- **M2a** : LiRA sur Cox, cohortes synthétiques.
- **M2b** : téléchargement et chargement de TCGA-BRCA.
- **M2c** : DeepSurv, puis LiRA sur TCGA-BRCA pour les deux modèles.

## Ce que j'ai vérifié

### LiRA apporte un gain net, surtout avec le score de risque

Essai jetable : cohorte de 400 patients, 86 % censurés, 128 modèles entraînés sur des moitiés
aléatoires, chacun attaqué à l'aide des 127 autres, 6 graines. TPR à 1 % de FPR, à remesurer
avec de nouvelles graines avant toute publication :

| Attaque | Décédés, 10 gènes | Décédés, 100 gènes | Censurés, 100 gènes |
|---|---|---|---|
| Seuil commun sur V (M1) | 0,042 ± 0,011 | 0,162 ± 0,065 | 0,009 ± 0,001 |
| LiRA sur V | 0,078 ± 0,020 | 0,196 ± 0,100 | 0,035 ± 0,003 |
| LiRA sur le score de risque R | 0,054 ± 0,014 | 0,418 ± 0,057 | 0,036 ± 0,002 |

1. **Les censurés fuient aussi**, environ 3,5 fois le hasard à 100 gènes. M1 ne le voyait pas :
   sa conclusion « presque pas » devra être nuancée.
2. **R fait mieux que V quand le modèle surapprend**, moins bien sinon.
3. **Il faut assez de modèles fantômes** : avec 16, LiRA sur V fait moins bien que le seuil
   commun à 10 gènes.

### TCGA-BRCA (API du GDC, version 46.0)

- Expression : 1 231 fichiers, tous en accès ouvert, 5,2 Go au total, dont 1 111 échantillons
  de tumeur primaire pour 1 095 patients.
- 1 061 patients complets (expression, durée positive, âge, stade), dont **145 décès**.
- Durée de suivi : à prendre dans `follow_ups`, le champ de `diagnoses` est presque vide.
- 815 durées distinctes. 95 patients sans origine ethnique déclarée.

### Bibliothèques et matériel

- **scikit-survival 0.28.0 stocke aussi toutes les durées d'entraînement**, pour Cox comme
  pour la forêt de survie. La fuite B ne concerne donc pas que lifelines.
- DeepSurv (530 patients, 1 000 gènes, 200 itérations) : 0,3 s pour un modèle, et 0,3 s
  aussi pour 64 modèles entraînés ensemble sur ton GPU.

### Travaux existants

Aucun résultat trouvé pour LiRA sur des modèles de survie ; la recherche n'est pas exhaustive.
En revanche, **la sensibilité des dates d'événement est déjà discutée pour le Cox fédéré**. B
ne doit donc pas être présentée comme une découverte. Sources à lire en M2a.

## Choix du score dans LiRA

LiRA compare un patient à lui-même, dans des modèles qui l'ont vu ou non. Sa durée et son
statut ne changent pas : sa contribution à la vraisemblance ne varie que par son score de
risque et par la courbe de base.

| Approche | Avantage | Inconvénient |
|---|---|---|
| 1. V seul | Continuité avec M1 | Bruité par la courbe de base, exige une population de référence |
| **2. R en principal, V en comparaison (recommandée)** | Plus fort en surapprentissage, ne demande que les scores, applicable à tout modèle | S'écarte du signal de M1 |
| 3. R et V combinés | Peut-être plus fort | Plus de paramètres à estimer avec peu de modèles |

R est centré sur la moyenne de la cohorte, car le score d'un modèle de Cox est défini à une
constante près. TCGA n'ayant pas de population de référence externe, l'approche 2 évite aussi
d'en sacrifier une partie.

## M2a : LiRA sur Cox

1. **Modèles fantômes.** Matrice explicite patients x modèles, construite avec `Split`. Tests :
   chaque modèle n'a vu que ses membres, et la cible ne figure jamais parmi ses fantômes.
2. **LiRA.** Rapport de vraisemblance entre deux gaussiennes par patient (vu, non vu).
3. **Mesure.** TPR à 1 % et 0,1 % de FPR par statut, selon le nombre de fantômes (16, 64, 127).
   Les paires patient-modèle ne sont pas indépendantes : la dispersion vient des graines.
4. **Audit d'un modèle donné.** Rapport par patient, à partir du modèle, de sa cohorte et de la
   recette d'entraînement, nécessaire pour les fantômes.
5. **Documentation.** Nuancer la conclusion sur les censurés, étendre B à scikit-survival.

## M2b : TCGA-BRCA

1. **Script de téléchargement** depuis le GDC : version des données notée, sommes MD5
   vérifiées, reprise après coupure. Tout va dans `data/`, ignoré par Git.
2. **Chargeur** vers `Cohort` : un échantillon de tumeur primaire par patient, `log2(TPM + 1)`,
   exclusions comptées et documentées. Testé en CI sur de faux fichiers au même format.
3. **Sélection et normalisation des gènes sur l'entraînement seul**, sinon les patients non
   membres influencent le modèle.
4. **Contrôle renforcé.** `verify.sh` refuse aussi les identifiants UUID de patients du GDC.
5. **Publication agrégée uniquement**, jamais sous 10 patients par groupe.

## M2c : DeepSurv et mesures réelles

1. **PyTorch en extra `[deep]`**, avec `torch.device`, sans CUDA supposé. La CI ajoute une
   tâche avec PyTorch CPU ; sans PyTorch, ces tests sont sautés et le reste passe.
2. **DeepSurv** : perte de Cox, `predict_risk` et risque de base, entraînement par lots de
   modèles pour les fantômes. Vérifié par rapport à Cox sur données linéaires.
3. **Expérience sur TCGA-BRCA** : Cox et DeepSurv, 128 modèles par graine, au moins 5 graines,
   avec le c-index hors entraînement à côté de chaque risque mesuré.

## Critères d'acceptation

- **Contrôle négatif :** si l'on mélange les étiquettes membre / non-membre, le TPR retombe au
  niveau du FPR.
- Avec 127 fantômes, LiRA dépasse le seuil commun de M1 sur les mêmes modèles. Sinon, le
  résultat est publié tel quel.
- Même graine et même machine donnent le même résultat sur CPU. Entre CPU et GPU, une
  tolérance est fixée et documentée.
- `verify.sh` et la CI passent, en moins de 2 minutes sur CPU, sans téléchargement.

## Risques

- **145 décès, soit environ 72 par modèle.** Les écarts seront larges, et le TPR à 0,1 % de FPR
  repose sur des paires répétées, non sur des patients différents. À écrire à côté des chiffres.
- **Une seule cohorte réelle.** Les graines font varier découpes et initialisations, pas les
  patients : la variance ne dira rien de la généralisation à un autre hôpital.
- **Cox avec 1 000 gènes** peut être lent ou instable avec lifelines. À mesurer d'abord, sinon
  se limiter aux 100 gènes les plus variables.

## Hors périmètre

Sous-groupes (M3), parades (M4), forêt de survie, sous-types moléculaires, absents des champs
du GDC utilisés ici.

## Actions qui demanderont ton accord

- Télécharger environ 4,7 Go depuis le GDC sur ta machine (M2b).
- Ouvrir puis fusionner chaque pull request.
