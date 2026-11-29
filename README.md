# HeartBeat-Net

Projet MTI865 : segmentation semi-supervisée et diagnostic automatique sur IRM cardiaque (challenge ACDC).

- **Tâche 1, segmentation** : pour chaque pixel, fond, ventricule droit (VD), myocarde (Myo) ou ventricule gauche (VG).
- **Tâche 2, diagnostic** : groupe du patient parmi NOR, MINF, DCM, HCM et RV, par transfert depuis le réseau de segmentation.

## Évaluer nos modèles (pour le correcteur)

Les modèles entraînés sont inclus dans le dépôt. Les données ACDC doivent être dans un dossier `Data/` placé à côté du dossier `HeartBeat-Net` (`Data/train`, `Data/val`) ; sur Kaggle, le chemin est trouvé tout seul.

```bash
pip install -r requirements.txt
```

**Segmentation** (depuis `semi-supervised/`) :

```bash
python3 evaluer_segmentation.py models/mean_teacher/last.pth eval
python3 evaluer_segmentation.py models/mean_teacher_final/last.pth predict <dossier_des_images>
```

- `eval` : Dice, Hausdorff et ASD sur la validation (avec post-traitement).
- `predict` : un masque PNG par image (valeurs 0, 85, 170, 255, même nom que l'image) dans `predictions_test/`.

**Diagnostic** (depuis `classification/`) :

```bash
python3 evaluer_classification.py ../semi-supervised/models/mean_teacher_final/last.pth models/classifier.pth eval
python3 evaluer_classification.py ../semi-supervised/models/mean_teacher_final/last.pth models/classifier.pth predict <dossier_des_images>
```

- `eval` : patients bien classés et rappel par classe, comparés à `groupes.csv`.
- `predict` : `predictions_diagnostic.csv` (patient, groupe prédit, confiance). Les images doivent s'appeler `patientXXX_YY_ZZ.png` (patient, instant, coupe), avec les deux instants ED et ES.

Les deux scripts choisissent CUDA ou CPU tout seuls.

## Modèles inclus

| Fichier | Contenu |
|---|---|
| `baseline/models/final_dice/last.pth` | baseline+ : UNet amélioré, supervisé |
| `semi-supervised/models/pseudo_labels/last.pth` | essai semi-supervisé : pseudo-labels |
| `semi-supervised/models/mean_teacher/last.pth` | Mean Teacher entraîné sur l'entraînement seul : **modèle des résultats ci-dessous** |
| `semi-supervised/models/mean_teacher_final/last.pth` | **modèle rendu** : même recette, réentraîné sur entraînement + validation |
| `classification/models/classifier.pth` | ensemble de 10 petits réseaux de diagnostic (mesures du cœur par `mean_teacher_final`) |

Les hyperparamètres ont été choisis sur la validation avec le Mean Teacher entraîné sur l'entraînement seul. Le modèle rendu a ensuite été réentraîné avec la même recette sur l'entraînement et la validation réunis : son score sur la validation n'est donc pas un résultat. On garde toujours le **dernier** modèle (`last.pth`) : aucune époque n'est choisie sur la validation.

## Résultats (validation, 74 images)

### De la baseline au Mean Teacher

Dernier modèle de chaque méthode, avec post-traitement (sauf la baseline, sans post-traitement ; détail et balayage des 6 learning rates dans `resultats/ablation/run_baseline/`). Dice moyen des 10 dernières époques pour comparer les méthodes. ASD = distance moyenne entre les contours, Hausdorff = la pire.

| Méthode | Dice moyen (10 dernières ép.) | CE | Dice VD / Myo / VG | Hausdorff (px) | ASD (px) | Paramètres |
|---|---|---|---|---|---|---|
| Baseline (UNet du prof, CE seule, lr 1e-3, 150 ép.) | 0.634 | 0.051 | 0.656 / 0.592 / 0.827 | 29.1 / 17.3 / 18.4 | 7.06 / 2.75 / 3.13 | 60 664 |
| Baseline+ (UNet amélioré) | 0.818 | 0.039 | 0.807 / 0.754 / 0.897 | 15.1 / 10.4 / 5.6 | 4.71 / 2.50 / 1.73 | 3 844 388 |
| Pseudo-labels | 0.778 | 0.061 | 0.767 / 0.696 / 0.853 | 17.7 / 15.4 / 7.5 | 5.50 / 3.81 / 2.69 | 3 844 388 |
| **Mean Teacher** | **0.854** | **0.027** | **0.841 / 0.786 / 0.926** | **12.3 / 9.8 / 4.1** | **4.06 / 2.26 / 1.24** | 3 844 388 |

### Étude d'ablation de la tâche 1A et FixMatch

`baseline/ablation.ipynb` part du UNet du prof et ajoute une seule technique à la fois, avec 3 graines par version (lr 3e-3, 150 époques, Adam, batch 8) :

| Version | Ce qui change |
|---|---|
| Baseline | UNet du prof (60 664 paramètres), entropie croisée seule, sans augmentation |
| V1 | + augmentation (rotation, zoom, translation, luminosité, contraste ; sans retournement) |
| V1n | + normalisation de chaque image (z-score) |
| V2 | + perte CE + Dice |
| V3 | + padding |
| V4 | + 8 fois plus de filtres (3 844 388 paramètres, même architecture que la baseline+) |
| V5 | + 2 convolutions par niveau |
| V4b | V4 + scheduler cosinus, lr 1e-3, écrêtage des intensités (percentiles 1 et 99) |
| V4b + FixMatch | V4b + images sans masque (seuil de confiance 0,95, poids 1, montée sur 30 époques) |

Toutes les métriques y sont moyennées sur les 10 dernières époques puis sur les 3 graines (moyenne ± écart-type).

Baseline : `resultats/ablation/run_baseline/` (balayage de 6 learning rates, de 1e-4 à 3e-2 ; 1e-3 retenu avec un Dice moyen de 0.634 sur les 10 dernières époques ; 1e-4 et 3e-4 n'apprennent presque rien en 150 époques).

Variantes : un dossier par run Kaggle dans `resultats/ablation/` (tableaux CSV, figures, notebook exécuté `notebook_execute.ipynb`) :

| Variante | Run | lr | Graines | Dice moyen | CE | Hausdorff (px) | ASD (px) | Paramètres |
|---|---|---|---|---|---|---|---|---|
| V3 (+ padding) | `run_v3_v4_v5` | 3e-3 | 3 | 0.735 ± 0.018 | 0.079 ± 0.012 | 15.05 ± 2.58 | 4.23 ± 0.30 | 60 664 |
| V4 (+ filtres x8) | `run_v3_v4_v5` | 3e-3 | 3 | 0.815 ± 0.003 | 0.056 ± 0.002 | 9.87 ± 0.18 | 2.83 ± 0.12 | 3 844 388 |
| V5 (+ 2 conv par niveau) | `run_v3_v4_v5` | 3e-3 | 3 | 0.783 ± 0.025 | 0.080 ± 0.015 | 11.23 ± 1.72 | 2.86 ± 0.29 | 7 765 508 |
| V4 + cosinus, lr 1e-3 (sans écrêtage) | `run_v4b_fixmatch` | 1e-3 | 1 | 0.831 | 0.043 | 10.97 | 3.18 | 3 844 388 |
| V4b (+ cosinus, lr 1e-3, écrêtage) | `run_v4b_fixmatch` | 1e-3 | 3 | 0.819 ± 0.008 | 0.045 ± 0.003 | 9.93 ± 0.53 | 2.82 ± 0.29 | 3 844 388 |
| V4b + FixMatch | `run_v4b_fixmatch` | 1e-3 | 3 | 0.808 ± 0.033 | 0.051 ± 0.015 | 8.93 ± 1.54 | 2.41 ± 0.29 | 3 844 388 |

Dice par structure (VD / Myo / VG) : V3 0.699 / 0.678 / 0.827 ; V4 0.777 / 0.768 / 0.901 ; V5 0.746 / 0.734 / 0.870 ; V4 + cosinus 0.806 / 0.772 / 0.914 ; V4b 0.796 / 0.763 / 0.898 ; V4b + FixMatch 0.783 / 0.758 / 0.883.

Lecture : le gros gain vient des 8 fois plus de filtres (V3 0.735 → V4 0.815) ; une 2e convolution par niveau fait moins bien (V5 0.783, deux fois plus de paramètres pour 204 images). La V4b retrouve la baseline+ (0.819 contre 0.818 : même architecture, recette proche). FixMatch ne bat pas la V4b en Dice (0.808) et varie beaucoup d'une graine à l'autre (0.842, 0.763, 0.819), mais améliore les contours (Hausdorff et ASD plus bas). Les résultats des versions V1, V1n et V2 ne sont pas dans le dépôt.

### Test sur 50 patients inconnus

`semi-supervised/performances_mean_teacher_test_ACDC.pdf` : le modèle rendu (`mean_teacher_final/last.pth`) évalué sur les 50 patients du dossier `testing` d'ACDC (patients 101 à 150, ED et ES), jamais vus pendant l'entraînement. Dice calculé par volume 3D, distances en millimètres :

| | VD | Myo | VG | Moyenne |
|---|---|---|---|---|
| Dice | 0.767 | 0.766 | 0.851 | **0.795** |
| ASD (mm) | 4.91 | 2.18 | 2.01 | 3.03 |

Hausdorff moyen : 32.3 mm. Structure la plus difficile : le VD en systole (Dice 0.731).

### Diagnostic

Validation croisée en 5 plis par patient (66 patients) :

| Méthode | Patients bien classés |
|---|---|
| Encodeur du UNet gelé + tête | 18 / 66 = 27 % |
| Encodeur du UNet réentraîné + tête | 17 / 66 = 26 % |
| **Mesures du cœur par le UNet + ensemble de 10 réseaux** | **56 / 66 = 84.8 %** |

Toutes les figures et les tableaux sont dans `resultats/` (courbes, matrices de confusion, exemples de prédictions, mesures par maladie), et ceux de l'étude d'ablation dans `resultats/ablation/` (un dossier par run).

## Organisation

```
commun/                   code partagé par toutes les parties
  UNet_Base.py                      UNet (32 à 512 filtres, padding)
  medicalDataLoader.py              chargement des données, augmentation, images non annotées, pseudo-labels
  utils.py                          DiceLoss, Dice, Hausdorff, ASD, post-traitement, évaluation, figures
baseline/                 Tâche 1A
  ablation.ipynb                    baseline du prof et étude d'ablation (V1 à V5, V4b, V4b + FixMatch)
  evaluation_ablation.py            CE, Dice, Hausdorff, ASD, moyennes sur les graines, tableaux, figures
  baseline_plus.ipynb               baseline+ : 32 à 512 filtres, padding, CE + Dice, augmentation, cosinus
semi-supervised/          Tâche 1B
  pseudo_labels.ipynb               essai : pseudo-labels
  mean_teacher.ipynb                méthode retenue : Mean Teacher (réglage FINAL : entraînement + validation)
  figures.ipynb                     figures (écrites dans resultats/) et tableau des résultats
  evaluer_segmentation.py           évaluation ou prédiction en ligne de commande
  performances_mean_teacher_test_ACDC.pdf   test du modèle rendu sur 50 patients inconnus
classification/           Tâche 2
  classification_encodeur.ipynb     essai : encodeur du UNet + tête (réglage FREEZE)
  classification.ipynb              méthode retenue : mesures du cœur + ensemble de réseaux
  classification_utils.py           patients, paires ED/ES, mesures du cœur, modèles
  groupes.csv                       diagnostic de chaque patient (tiré de MetaData)
  evaluer_classification.py         évaluation ou prédiction en ligne de commande
resultats/                figures et tableaux du run final
  ablation/                         baseline, étude d'ablation et FixMatch (un dossier par run)
```

Les notebooks et scripts chargent le code partagé depuis `commun/` (une ligne `sys.path.insert` en tête) : il faut donc garder le dépôt entier et lancer chaque notebook depuis son dossier. L'étude d'ablation a ses propres fichiers dans `baseline/` (`*_ablation.py`, `progressBar.py`), avec un UNet configurable.

## Réentraîner

Chaque notebook se lance depuis son dossier, dans cet ordre : `baseline/`, `semi-supervised/pseudo_labels`, `semi-supervised/mean_teacher` (avec `FINAL = False` puis `True`), `semi-supervised/figures`, puis `classification/`. La classification a besoin de `mean_teacher_final/last.pth`. Le notebook `ablation.ipynb` a besoin de `medpy` (`pip install medpy` sur Kaggle) ; ses modèles normalisent chaque image (z-score), ils ne se chargent donc pas tels quels dans `evaluer_segmentation.py`.
