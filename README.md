# HeartBeat-Net

Segmentation d'IRM cardiaques avec peu d'annotations, puis diagnostic du patient à partir de la segmentation.
Projet de MTI865 (Apprentissage profond pour la vision par ordinateur, ÉTS), sur les données du challenge ACDC.

**Équipe** : Enes Ozkosar, Nadir Haloui, Hugo Munaretto

![Exemples de prédictions du modèle retenu](resultats/3_semi-supervise/07_tache1_exemples_predictions_mean_teacher.png)

*Validation : l'image, le vrai masque, la prédiction du Mean Teacher. En jaune le ventricule gauche (VG), en vert le myocarde (Myo), en bleu le ventricule droit (VD).*

## Résultats

**Tâche 1, segmentation** (74 images de validation) :

| Modèle | Dice moyen (10 dern. époques) | Dice VD / Myo / VG | Hausdorff VD / Myo / VG (px) | ASD VD / Myo / VG (px) |
|---|---|---|---|---|
| Baseline (UNet de départ) | 0,634 | 0,656 / 0,592 / 0,827 | 29,1 / 17,3 / 18,4 | 7,06 / 2,75 / 3,13 |
| Baseline+ (notre UNet) | 0,818 | 0,807 / 0,754 / 0,897 | 15,1 / 10,4 / 5,6 | 4,71 / 2,50 / 1,73 |
| **Mean Teacher (retenu)** | **0,854** | **0,841 / 0,786 / 0,926** | **12,3 / 9,8 / 4,1** | **4,06 / 2,26 / 1,24** |

Les scores par structure sont ceux du dernier modèle. Hausdorff = pire écart entre le contour prédit et le vrai, ASD = écart moyen. Plus bas = mieux.

**Tâche 2, diagnostic** (66 patients, validation croisée en 5 plis) : **56 / 66 bien classés, soit 84,8 %** (F1 macro 84,9 %).

## Démarrage rapide

Décompresser le zip, puis :

```bash
cd HeartBeat-Net
pip install -r requirements.txt
```

Le même code est sur GitHub : https://github.com/Enes-ozko/HeartBeat-Net (branche `main`).

Le dossier `Data/` du challenge se place **à côté** du dossier `HeartBeat-Net/` :

```
Data/
  train/Img  train/GT  train/Img-Unlabeled
  val/Img    val/GT
HeartBeat-Net/
```

Les données : 204 images annotées et 1 004 non annotées pour l'entraînement, 74 images annotées pour la validation. Chaque pixel a l'une de 4 classes : fond, VD, Myo, VG.

### Tester la segmentation

```bash
cd semi-supervised
python3 evaluer_segmentation.py models/mean_teacher/last.pth eval
python3 evaluer_segmentation.py models/mean_teacher_final/last.pth predict <dossier_des_images>
```

- `eval` calcule Dice, Hausdorff et ASD sur la validation. Avec `models/mean_teacher` (entraîné sur l'entraînement seul), on retrouve 0,841 / 0,786 / 0,926.
- `predict` segmente un dossier d'images et écrit les masques dans `predictions_test/` (0 fond, 85 VD, 170 Myo, 255 VG).
- `models/mean_teacher_final` est le modèle rendu : même recette, réentraîné sur entraînement + validation. Sur la validation, il a donc vu les images, et son score (0,947) ne compte pas.

### Tester le diagnostic

```bash
cd classification
python3 evaluer_classification.py ../semi-supervised/models/mean_teacher_final/last.pth models/classifier.pth predict <dossier_des_images>
```

Les images doivent être nommées `patientXXX_YY_ZZ.png`. Le diagnostic de chaque patient est écrit dans `predictions_diagnostic.csv`. Sans argument, le script évalue les 66 patients d'entraînement. Le classifieur rendu les a tous vus, donc le score honnête est celui de la validation croisée (84,8 %, dans `classification.ipynb`).

Si `Data/` n'est pas à côté de `HeartBeat-Net/`, ajouter `--data <chemin_vers_Data>` aux deux scripts. `-h` affiche toutes les options.

### Charger le modèle dans Python

```python
import sys, torch
sys.path.insert(0, 'commun')
from UNet_Base import UNet

model = UNet(num_classes=4)
model.load_state_dict(torch.load('semi-supervised/models/mean_teacher_final/last.pth', map_location='cpu'))
model.eval()
```

Entrée : image en niveaux de gris entre 0 et 1, tenseur `(N, 1, H, W)`. Sortie : `(N, 4, H, W)`, puis `argmax` sur la dimension 1 (0 fond, 1 VD, 2 Myo, 3 VG).

## Organisation du dépôt

```
baseline/              étapes 1 et 2
  baseline.ipynb         UNet de départ, choix du learning rate
  ablation.ipynb         ajout des blocs un par un (et FixMatch)
  baseline_plus.ipynb    notre UNet amélioré
  unet.py, dataset.py, tools.py, evaluation.py, progress_bar.py
  models/final_dice/     modèle de la baseline+
commun/                code de la baseline+, repris par la suite
  UNet_Base.py           UNet 32 → 512 filtres
  medicalDataLoader.py   chargement des images, augmentation
  utils.py               pertes, Dice, Hausdorff, ASD, post-traitement, figures
semi-supervised/       étape 3
  pseudo_labels.ipynb    essai : pseudo-labels
  mean_teacher.ipynb     méthode retenue
  figures.ipynb          figures et tableau de la tâche 1
  evaluer_segmentation.py
  models/                pseudo_labels, mean_teacher, mean_teacher_final (modèle rendu)
classification/        étape 4
  classification_encodeur.ipynb   essai : encodeur du UNet + tête
  classification.ipynb            méthode retenue : mesures du cœur + 10 réseaux
  classification_utils.py, evaluer_classification.py
  groupes.csv                     diagnostic de chaque patient d'entraînement
  models/classifier.pth
resultats/             tableaux et figures, un dossier par étape
```

Sur GitHub, chaque étape a aussi sa branche, et chaque branche reprend la précédente :

| Branche | Contenu |
|---|---|
| `1-baseline` | le UNet de départ et le choix du learning rate |
| `2-baseline-plus` | l'étude d'ablation et la baseline+ |
| `3-semi-supervise` | pseudo-labels, FixMatch, Mean Teacher |
| `4-classification` | le diagnostic (projet complet, comme `main`) |

## Le parcours

**Règle d'évaluation, la même partout** : on garde toujours le **dernier** modèle, jamais la meilleure époque choisie sur la validation. On compare les méthodes sur le Dice moyen des **10 dernières époques**.

### 1. La baseline

On part du UNet fourni pour le projet : 60 664 paramètres, entropie croisée seule, sans augmentation, Adam, batch 8, 150 époques. On l'entraîne avec 6 learning rates, avec la même graine.

| Learning rate | 1e-4 | 3e-4 | **1e-3** | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|---|---|
| Dice moyen | 0,000 | 0,109 | **0,634** | 0,629 | 0,620 | 0,628 |

![Balayage du learning rate](resultats/1_baseline/fig_lr_sweep.png)

Retenu : **lr 1e-3, Dice 0,634**. Avec 1e-4 et 3e-4, le réseau n'apprend presque rien en 150 époques.

### 2. Améliorer le UNet

**Étude d'ablation** : on ajoute **un seul bloc à la fois**, avec 3 graines par version, pour mesurer ce que chaque bloc apporte.

| Version | Ce qu'on ajoute | Pourquoi | Décision |
|---|---|---|---|
| V1 | augmentation (rotation, zoom, translation, luminosité, contraste) | seulement 204 images annotées | retenu |
| V1n | normalisation de chaque image | la luminosité moyenne va de 12 à 65 selon l'IRM | retenu (+0,07 de Dice) |
| V2 | perte CE + Dice | 97 % des pixels sont du fond : avec la CE seule, le réseau prédit « tout fond » | retenu |
| V3 | padding | sans padding, les cartes rétrécissent puis sont ré-étirées : contours flous | retenu |
| V4 | 8 fois plus de filtres (3,8 M paramètres) | le Dice plafonnait sans surapprendre | retenu |
| V5 | 2 convolutions par niveau | voir plus large à chaque résolution | rejeté |
| V4b | scheduler cosinus, lr 1e-3, écrêtage des intensités | le dernier modèle oscillait d'une époque à l'autre | retenu |

| Variante (3 graines) | Dice moyen | Hausdorff (px) | ASD (px) | Paramètres |
|---|---|---|---|---|
| V3 (+ padding) | 0,735 ± 0,018 | 15,05 ± 2,58 | 4,23 ± 0,30 | 60 664 |
| V4 (+ filtres ×8) | 0,815 ± 0,003 | 9,87 ± 0,18 | 2,83 ± 0,12 | 3 844 388 |
| V5 (+ 2 conv par niveau) | 0,783 ± 0,025 | 11,23 ± 1,72 | 2,86 ± 0,29 | 7 765 508 |
| V4b (+ cosinus, lr 1e-3, écrêtage) | 0,819 ± 0,008 | 9,93 ± 0,53 | 2,82 ± 0,29 | 3 844 388 |

Le plus gros gain vient des filtres en plus (0,735 → 0,815).

**Baseline+** : notre UNet avec ce qui a été retenu. Il a 32 → 512 filtres, du padding, la perte CE + Dice, l'augmentation, Adam 1e-3 avec scheduler cosinus et 100 époques. Un post-traitement garde ensuite la plus grosse tache de chaque structure. Résultat : **Dice 0,818**.

D'autres essais contre le déséquilibre des classes sont restés en option dans `baseline_plus.ipynb` (`DOUBLE_CONV`, `WEIGHTED_CE`, `FOCAL`). Comparés à une référence à 0,825 dans le même run, ils sont tous rejetés : double convolution 0,749, CE pondérée 0,805, focal loss 0,818.

### 3. Utiliser les images sans annotation

On a 1 004 images sans masque. On a essayé trois méthodes, toutes à partir de la recette de la baseline+.

| Méthode | Dice moyen | Dice VD / Myo / VG | Décision |
|---|---|---|---|
| Baseline+ (rappel, sans ces images) | 0,818 | 0,807 / 0,754 / 0,897 | |
| Pseudo-labels | 0,778 | 0,767 / 0,696 / 0,853 | rejeté |
| FixMatch (3 graines) | 0,808 ± 0,033 | 0,783 / 0,758 / 0,883 | rejeté |
| **Mean Teacher** | **0,854** | **0,841 / 0,786 / 0,926** | **retenu** |

- **Pseudo-labels** : le modèle supervisé annote les images, puis on réentraîne. Il réapprend ses propres erreurs.
- **FixMatch** : on prédit sur une version peu modifiée de l'image et on garde les pixels sûrs à plus de 0,95. Le réseau doit retrouver ces pseudo-labels sur une version très modifiée. Les résultats sont très instables d'une graine à l'autre (0,842 / 0,763 / 0,819), parce que 99 % des pixels dépassent 0,95. Avec un professeur EMA, c'est encore pire (0,608).
- **Mean Teacher** : un professeur, dont les poids sont une moyenne mobile (0,99) de ceux de l'élève, et l'élève voient chacun une version perturbée de la même image. L'élève doit donner les mêmes probabilités. La cible est douce, donc une erreur du professeur pèse peu. C'est la meilleure méthode sur toutes les mesures.

![Courbes de validation des trois méthodes](resultats/3_semi-supervise/01_tache1_courbes_Dice_Hausdorff_3_methodes.png)

### 4. Le diagnostic

On prédit le groupe du patient : NOR (normal), MINF (infarctus), DCM (cœur dilaté), HCM (paroi épaissie) ou RV (ventricule droit anormal).

| Méthode | Bien classés | Exactitude | Décision |
|---|---|---|---|
| Encodeur du UNet gelé + tête | 18 / 66 | 27 % | rejeté |
| Encodeur du UNet réentraîné + tête | 17 / 66 | 26 % | rejeté |
| **Mesures du cœur + 10 réseaux** | **56 / 66** | **84,8 %** | **retenu** |

Le UNet rendu segmente chaque patient à deux instants : fin de remplissage (ED) et fin de contraction (ES). On en tire 10 mesures : volumes du VG, du VD et du myocarde, fractions d'éjection, rapports VD/VG et Myo/VG. Ensuite, 10 petits réseaux (10 → 32 → 5) votent. Les patients normaux sont tous reconnus. Les erreurs viennent surtout des infarctus et des parois épaissies.

<img src="resultats/4_classification/11_tache2_matrice_confusion_methode_retenue.png" width="380" alt="Matrice de confusion du diagnostic">

## Refaire les entraînements

Ouvrir chaque notebook depuis son dossier et tout exécuter. Tout ce qu'on a testé est là :

| Étape | Notebook | Ce qu'il entraîne |
|---|---|---|
| 1 | `baseline/baseline.ipynb` | UNet de départ, 6 learning rates |
| 2 | `baseline/ablation.ipynb` | V1, V1n, V2, V3, V4, V5, V4b sur 3 graines, FixMatch et FixMatch avec professeur EMA |
| 2 | `baseline/baseline_plus.ipynb` | baseline+ ; essais `DOUBLE_CONV`, `WEIGHTED_CE`, `FOCAL` |
| 3 | `semi-supervised/pseudo_labels.ipynb` | pseudo-labels |
| 3 | `semi-supervised/mean_teacher.ipynb` | Mean Teacher (`FINAL = True` : entraînement + validation) |
| 3 | `semi-supervised/figures.ipynb` | figures et tableau de la tâche 1 |
| 4 | `classification/classification_encodeur.ipynb` | encodeur du UNet gelé, puis réentraîné, + tête |
| 4 | `classification/classification.ipynb` | mesures du cœur + 10 réseaux |

Dans `ablation.ipynb`, `A_LANCER` choisit les variantes à entraîner. Les pseudo-labels partent du modèle de la baseline+, et le diagnostic part du Mean Teacher rendu. Nos entraînements ont tourné sur GPU (Kaggle). Sur Kaggle, les notebooks trouvent les données tout seuls.
