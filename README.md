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

Cette branche : **`1-baseline`**.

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
