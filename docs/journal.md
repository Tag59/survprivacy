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

## 2026-12-27 : M2a, LiRA sur Cox

**Décision.** Score de risque R en principal, V en comparaison.

**Ce qui ressort, sur données synthétiques.** LiRA trouve des fuites chez les censurés, que
le seuil commun ne voyait pas. La conclusion de M1 sur les censurés est corrigée dans le
README et dans `docs/method.md`.

**Erreur évitée.** La première version de `audit_model` entraînait des fantômes plus petits
que le modèle audité. Résultat : aucun décédé membre signalé, soit une fausse assurance
complète. Les tests passaient. C'est le contrôle de calibration sur des patients étrangers
au modèle qui l'a révélé. Règle : toujours regarder `exposure` chez les non-membres.

**Travaux lus.** Bonomi et al. (2020) couvrent déjà la fuite par les marches d'une courbe de
survie : B n'est pas une découverte. Non lus, faute d'accès : medRxiv
10.1101/2024.10.09.24315159, et le corps d'arXiv 2202.03758 et 2409.04716.

**Pour M2c.** Mesurer le temps de Cox avec 1 000 gènes avant de lancer les fantômes.

## 2026-12-27 : M2b, chargeur TCGA-BRCA

**Fait.** Téléchargement depuis le GDC et construction de la cohorte, testés contre un faux
serveur local. Aucune donnée réelle téléchargée. Le mode plan, lancé sur le vrai GDC, annonce
1 095 fichiers et 4,6 Go, tous en accès ouvert (version 46.0).

**Reste à confirmer au premier vrai téléchargement.** Le format exact des fichiers (décrit
d'après la documentation et des exemples publics), les effectifs après exclusions et la
présence de patients avec plusieurs diagnostics.

**Temps, sur données inventées de taille réelle.** Lecture de tous les fichiers : environ
40 s, puis cache. Cox : 0,2 s avec 100 gènes, 0,7 s avec 300, 8 s avec 1 000. M2c se limitera
à 100 ou 300 gènes pour Cox.

**Choix à discuter.** Les stades 0 et X sont exclus. L'origine ethnique non déclarée est
gardée comme catégorie, pour ne pas faire disparaître ces patients de l'analyse de M3.

## 2026-12-28 : premier vrai téléchargement de TCGA-BRCA

**Fait.** Les 1 095 fichiers (version 46.0) sont téléchargés et contrôlés, en 12 minutes. Le
format est celui attendu. Première lecture : 55 s, puis cache.

**Erreur trouvée grâce aux vraies données.** Le GDC liste plusieurs diagnostics pour certains
patients (autre cancer, métastase, récidive), dans un ordre quelconque. Le chargeur prenait le
premier stade venu. Il prend maintenant celui du diagnostic marqué comme maladie principale.
Le faux serveur ne pouvait pas le révéler : il ne donnait qu'un diagnostic par patient.

**Cohorte.** 1 048 patients gardés, dont 139 décédés.

**À prévoir.** Le stade IV et certaines catégories d'origine ethnique sont très petits : pour
M3, il faudra regrouper ou ne rien publier sous 10 patients. Environ 400 gènes sont constants,
ce que la sélection par variance écarte.

## 2027-01-01 : M2c, DeepSurv et TCGA-BRCA

**Ce qui ressort.** Sur de vrais patients, LiRA retrouve des membres bien plus souvent que le
hasard, et d'autant plus que le modèle surapprend. Cox à 100 gènes est à la fois le plus précis
et le moins exposé des quatre modèles. DeepSurv fuit plus que Cox, aussi en synthétique.

**Piège évité.** Sur TCGA, l'écart-type entre graines est minuscule, car toutes réutilisent les
mêmes patients. Publié seul, il aurait fait croire à une grande précision. J'ai ajouté l'erreur
type entre patients.

**Réglages.** Choisis sur le c-index hors entraînement, avec d'autres graines mais les mêmes
patients de TCGA. Le c-index publié peut donc être très légèrement optimiste.

**Matériel.** CPU et GPU donnent le même DeepSurv à la précision du calcul. Le GPU n'apporte
presque rien à cette taille : tout a été mesuré sur CPU.

**Pour M4.** L'arrêt précoce est la première parade à mesurer. La perte de Cox lie les patients
entre eux : DP-SGD demandera une autre perte.
