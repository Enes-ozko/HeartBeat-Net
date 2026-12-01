# HeartBeat-Net

Projet MTI865 (challenge ACDC) : segmentation semi-supervisée d'IRM cardiaques, puis diagnostic automatique.

**Équipe** : Enes Ozkosar, Nadir Haloui, Hugo Munaretto

## Les branches du projet

Chaque branche reprend la précédente et ajoute une étape. La dernière contient tout le projet.

| Branche | Contenu |
|---|---|
| `1-baseline` | le UNet de départ et le choix du learning rate |
| `2-baseline-plus` | l'étude d'ablation (un bloc à la fois) et notre UNet amélioré, la baseline+ |
| `3-semi-supervise` | les images sans annotation : pseudo-labels, FixMatch, Mean Teacher |
| `4-classification` | le diagnostic du patient (projet complet) |

Cette branche : **`4-classification`**.

## Données

Le dossier `Data/` du challenge (avec `train/Img`, `train/GT`, `train/Img-Unlabeled`, `val/Img`, `val/GT`) se place à côté du dossier `HeartBeat-Net/`. Sur Kaggle, le chemin du dataset est trouvé tout seul.

- 204 images annotées et 1 004 images sans annotation pour l'entraînement ;
- 74 images annotées pour la validation ;
- 4 classes par pixel : fond, ventricule droit (VD), myocarde (Myo), ventricule gauche (VG).

```bash
pip install -r requirements.txt
```

**Règle d'évaluation (tout le projet)** : on garde toujours le **dernier** modèle (jamais la meilleure époque choisie sur la validation) et on compare les méthodes sur le Dice moyen des **10 dernières époques**. Hausdorff = pire écart entre les contours, ASD = écart moyen (en pixels, plus bas = mieux).

## Étape 1 : la baseline (`baseline/`)

Le UNet de départ fourni pour le projet : 60 664 paramètres, entropie croisée seule, sans augmentation, Adam, batch 8, 150 époques. On l'entraîne avec 6 learning rates (de 1e-4 à 3e-2), même graine, pour choisir le meilleur.

| Learning rate | Dice moyen (10 dernières ép.) | CE de validation |
|---|---|---|
| 1e-4 | 0,000 | 0,450 |
| 3e-4 | 0,109 | 0,090 |
| **1e-3** | **0,634** | **0,051** |
| 3e-3 | 0,629 | 0,088 |
| 1e-2 | 0,620 | 0,080 |
| 3e-2 | 0,628 | 0,063 |

Retenu : **lr 1e-3, Dice 0,634**. Dernier modèle : Dice VD 0,656 / Myo 0,592 / VG 0,827, Hausdorff 29,1 / 17,3 / 18,4 px, ASD 7,06 / 2,75 / 3,13 px. Avec 1e-4 et 3e-4, le réseau n'apprend presque rien en 150 époques.

```
baseline/
  baseline.ipynb        entraînement des 6 learning rates, évaluation, figures
  unet.py               le UNet de départ
  dataset.py            chargement des images
  tools.py              Dice, conversion des masques, outils d'entraînement
  evaluation.py         CE, Dice, Hausdorff, ASD, tableaux et figures
  progress_bar.py       barre de progression
resultats/1_baseline/   tableau des 6 learning rates, courbes, exemples de prédictions
```

Lancer : ouvrir `baseline/baseline.ipynb` depuis le dossier `baseline/` et exécuter toutes les cellules (GPU conseillé). Les modèles vont dans `baseline/models/`, les figures dans `baseline/Results/`.

## Étape 2 : améliorer le UNet (`baseline/`)

### Étude d'ablation (`baseline/ablation.ipynb`)

On part de la baseline et on ajoute **un seul bloc à la fois**, avec 3 graines par version (moyenne ± écart-type), pour mesurer ce que chaque bloc apporte.

| Version | Ce qu'on ajoute | Pourquoi | Décision |
|---|---|---|---|
| V1 | augmentation (rotation, zoom, translation, luminosité, contraste ; sans retournement) | seulement 204 images annotées | retenu |
| V1n | normalisation de chaque image (z-score) | la luminosité moyenne varie de 12 à 65 selon l'IRM | retenu (+0,07 de Dice) |
| V2 | perte CE + Dice | 97 % des pixels sont du fond : avec la CE seule, le réseau reste bloqué sur « tout fond » | retenu |
| V3 | padding | sans padding, les cartes rétrécissent puis sont ré-étirées : contours flous | retenu |
| V4 | 8 fois plus de filtres (3,8 M paramètres) | le Dice plafonnait sans surapprendre : pas assez de capacité | retenu |
| V5 | 2 convolutions par niveau | voir plus large à chaque résolution | rejeté |
| V4b | V4 + scheduler cosinus, lr 1e-3, écrêtage des intensités | le dernier modèle oscillait d'une époque à l'autre | retenu (écrêtage sans effet) |

| Variante | Graines | Dice moyen | CE | Hausdorff (px) | ASD (px) | Paramètres |
|---|---|---|---|---|---|---|
| V3 (+ padding) | 3 | 0,735 ± 0,018 | 0,079 ± 0,012 | 15,05 ± 2,58 | 4,23 ± 0,30 | 60 664 |
| V4 (+ filtres ×8) | 3 | 0,815 ± 0,003 | 0,056 ± 0,002 | 9,87 ± 0,18 | 2,83 ± 0,12 | 3 844 388 |
| V5 (+ 2 conv par niveau) | 3 | 0,783 ± 0,025 | 0,080 ± 0,015 | 11,23 ± 1,72 | 2,86 ± 0,29 | 7 765 508 |
| V4 + cosinus, lr 1e-3 (sans écrêtage) | 1 | 0,831 | 0,043 | 10,97 | 3,18 | 3 844 388 |
| V4b (+ cosinus, lr 1e-3, écrêtage) | 3 | 0,819 ± 0,008 | 0,045 ± 0,003 | 9,93 ± 0,53 | 2,82 ± 0,29 | 3 844 388 |

Le plus gros gain vient des 8 fois plus de filtres (0,735 → 0,815). Les scores de V1, V1n et V2 ne sont pas dans les résultats sauvegardés (seul le gain de la normalisation, +0,07 sur 3 graines, a été noté).

### Baseline+ (`baseline/baseline_plus.ipynb`)

Notre UNet amélioré, avec la recette retenue par l'ablation : 32 → 512 filtres, padding, perte CE + Dice, augmentation sans retournement, Adam 1e-3 avec scheduler cosinus, 100 époques, puis un post-traitement qui garde la plus grosse tache de chaque structure.

| | Dice moyen | Dice VD / Myo / VG | Hausdorff (px) | ASD (px) | Paramètres |
|---|---|---|---|---|---|
| Baseline+ | 0,818 | 0,807 / 0,754 / 0,897 | 15,1 / 10,4 / 5,6 | 4,71 / 2,50 / 1,73 | 3 844 388 |

Autres essais contre le déséquilibre des classes, en option dans le notebook (`DOUBLE_CONV`, `WEIGHTED_CE`, `FOCAL`, tous à `False` par défaut). Même run, référence 0,825 :

| Essai | Dice moyen | Décision |
|---|---|---|
| Deux convolutions par niveau | 0,749 | rejeté |
| Deux convolutions + CE pondérée | 0,794 | rejeté |
| CE pondérée par classe | 0,805 | rejeté |
| Focal loss (gamma 2) | 0,818 | rejeté |

```
baseline/
  baseline.ipynb        étape 1 : les 6 learning rates
  ablation.ipynb        toutes les variantes ; A_LANCER choisit celles à entraîner
  baseline_plus.ipynb   entraînement et évaluation de la baseline+
  unet.py               UNet configurable (largeur, padding, double convolution)
  dataset.py, tools.py, evaluation.py, progress_bar.py
  models/final_dice/    dernier modèle de la baseline+ (last.pth) et historique
commun/                 code de la baseline+, repris par la suite du projet
  UNet_Base.py          UNet 32 → 512 filtres (option double convolution)
  medicalDataLoader.py  chargement des images et augmentation
  utils.py              perte Dice, focal loss, Dice, Hausdorff, ASD, post-traitement, figures
resultats/2_ablation/   tableaux des variantes (moyenne des 3 graines, par structure), comparaison V3 / V4 / V5
```

## Étape 3 : utiliser les images sans annotation (`semi-supervised/`)

1 004 images sans annotation : trois méthodes essayées à partir de la recette de la baseline+.

| Méthode | Dice moyen | Dice VD / Myo / VG | Hausdorff (px) | ASD (px) | Décision |
|---|---|---|---|---|---|
| Baseline+ (rappel, sans ces images) | 0,818 | 0,807 / 0,754 / 0,897 | 15,1 / 10,4 / 5,6 | 4,71 / 2,50 / 1,73 | |
| Pseudo-labels | 0,778 | 0,767 / 0,696 / 0,853 | 17,7 / 15,4 / 7,5 | 5,50 / 3,81 / 2,69 | rejeté |
| FixMatch (V4b + FixMatch, 3 graines) | 0,808 ± 0,033 | 0,783 / 0,758 / 0,883 | 8,93 ± 1,54 (moy.) | 2,41 ± 0,29 (moy.) | rejeté |
| **Mean Teacher** | **0,854** | **0,841 / 0,786 / 0,926** | **12,3 / 9,8 / 4,1** | **4,06 / 2,26 / 1,24** | **retenu** |

- **Pseudo-labels** : le modèle supervisé annote les images, puis on réentraîne. Il apprend ses propres erreurs (biais de confirmation).
- **FixMatch** (dans `baseline/ablation.ipynb`) : pseudo-labels sur une vue faible (confiance > 0,95), à retrouver sur une vue forte. Très instable selon la graine (0,842 / 0,763 / 0,819) : 99 % des pixels dépassent 0,95. Avec un professeur EMA et une montée sur 60 époques : 0,608 ± 0,153, pire encore. Piste arrêtée.
- **Mean Teacher** : un professeur (moyenne exponentielle 0,99 des poids de l'élève) et l'élève voient chacun une version légèrement perturbée de la même image ; l'élève doit donner les mêmes probabilités (MSE, poids 10, montée sur 30 époques). Cible douce : une erreur du professeur pèse peu. Meilleur sur toutes les mesures.

Le modèle rendu (`mean_teacher_final`) suit la même recette, réentraîné sur entraînement + validation (`FINAL = True`). Sur la validation, il donne donc un score trop élevé (Dice 0,947) : il a vu ces images.

### Charger le modèle

```python
import sys, torch
sys.path.insert(0, 'commun')
from UNet_Base import UNet

model = UNet(num_classes=4)
model.load_state_dict(torch.load('semi-supervised/models/mean_teacher_final/last.pth', map_location='cpu'))
model.eval()
```

Entrée : image en niveaux de gris passée par `to_tensor` (valeurs entre 0 et 1), tenseur `(N, 1, H, W)`. Sortie : `(N, 4, H, W)`, classes 0 fond, 1 VD, 2 myocarde, 3 VG (`argmax` sur la dimension 1).

### Tester

```bash
cd semi-supervised
python3 evaluer_segmentation.py models/mean_teacher/last.pth eval
python3 evaluer_segmentation.py models/mean_teacher_final/last.pth predict <dossier_des_images>
```

```
semi-supervised/
  pseudo_labels.ipynb       essai : pseudo-labels
  mean_teacher.ipynb        méthode retenue (FINAL = True : entraînement + validation)
  figures.ipynb             figures (écrites dans resultats/3_semi-supervise/) et tableau des résultats
  evaluer_segmentation.py   évaluation ou prédiction en ligne de commande
  models/                   pseudo_labels, mean_teacher (train seul), mean_teacher_final (modèle rendu)
resultats/3_semi-supervise/ courbes, Dice par structure, matrices de confusion, exemples, tableau de la tâche 1
```

## Étape 4 : le diagnostic (`classification/`)

Prédire le groupe du patient : NOR (normal), MINF (infarctus), DCM (cœur dilaté), HCM (cœur épaissi), RV (ventricule droit anormal). Validation croisée en 5 plis sur les 66 patients.

| Méthode | Bien classés | Exactitude | Décision |
|---|---|---|---|
| Encodeur du UNet gelé + tête | 18 / 66 | 27 % | rejeté |
| Encodeur du UNet réentraîné + tête | 17 / 66 | 26 % | rejeté |
| **Mesures du cœur + ensemble de 10 réseaux** | **56 / 66** | **84,8 %** | **retenu** |

Méthode retenue : le UNet rendu segmente les instants ED et ES de chaque patient, on calcule 10 mesures (volumes du VG, du VD et du myocarde, fractions d'éjection, rapports VD/VG et Myo/VG), puis 10 petits réseaux (10 → 32 → 5) votent. F1 macro 84,9 %, rappel par groupe : NOR 15/15, MINF 10/15, DCM 11/12, HCM 13/16, RV 7/8.

```bash
cd classification
python3 evaluer_classification.py ../semi-supervised/models/mean_teacher_final/last.pth models/classifier.pth predict <dossier_des_images>
```

```
classification/
  classification_encodeur.ipynb   essai : encodeur du UNet + tête (gelé ou réentraîné)
  classification.ipynb            méthode retenue : mesures du cœur + ensemble de réseaux
  classification_utils.py         patients, mesures du cœur, classifieurs
  evaluer_classification.py       évaluation ou prédiction en ligne de commande
  groupes.csv                     diagnostic de chaque patient d'entraînement
  models/classifier.pth           ensemble de 10 réseaux
resultats/4_classification/       mesures par maladie, matrices de confusion, tableau de la tâche 2
```
