# HeartBeat-Net

Projet MTI865 : segmentation semi-supervisée et diagnostic automatique sur IRM cardiaque (challenge ACDC).

- **Tâche 1, segmentation** : pour chaque pixel, fond, ventricule droit (VD), myocarde (Myo) ou ventricule gauche (VG).
- **Tâche 2, diagnostic** : groupe du patient parmi NOR, MINF, DCM, HCM et RV, par transfert depuis le réseau de segmentation.

## Charger le modèle (pour le correcteur)

Modèle rendu : `semi-supervised/models/mean_teacher_final/last.pth` (poids du UNet, `state_dict`). Définition du modèle : `commun/UNet_Base.py`.

```python
import sys, torch
sys.path.insert(0, 'commun')              # chemin vers commun/ depuis la racine du dépôt
from UNet_Base import UNet

model = UNet(num_classes=4)
model.load_state_dict(torch.load('semi-supervised/models/mean_teacher_final/last.pth', map_location='cpu'))
model.eval()
```

- **Entrée** : tenseur `(N, 1, H, W)`, image en niveaux de gris passée par `torchvision.transforms.functional.to_tensor` (valeurs entre 0 et 1, sans autre normalisation). Images ACDC du projet : 256 × 256.
- **Sortie** : `(N, 4, H, W)`, un score par classe : 0 fond, 1 ventricule droit, 2 myocarde, 3 ventricule gauche. Masque prédit : `model(x).argmax(dim=1)`.
- Post-traitement utilisé pour nos résultats (facultatif) : `keep_largest_component` de `commun/utils.py` (garde la plus grosse tache de chaque structure).

Testé avec Python 3.11, torch 2.9.1, torchvision 0.24.1, numpy 2.4.1, pillow 11.2.1, scipy 1.16.3, matplotlib 3.10.1 (CPU et CUDA).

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

### De la baseline+ au Mean Teacher

Dernier modèle de chaque méthode, avec post-traitement. Dice moyen des 10 dernières époques pour comparer les méthodes. ASD = distance moyenne entre les contours, Hausdorff = la pire.

| Méthode | Dice moyen (10 dernières ép.) | CE | Dice VD / Myo / VG | Hausdorff (px) | ASD (px) | Paramètres |
|---|---|---|---|---|---|---|
| Baseline+ (UNet amélioré) | 0.818 | 0.039 | 0.807 / 0.754 / 0.897 | 15.1 / 10.4 / 5.6 | 4.71 / 2.50 / 1.73 | 3 844 388 |
| Pseudo-labels | 0.778 | 0.061 | 0.767 / 0.696 / 0.853 | 17.7 / 15.4 / 7.5 | 5.50 / 3.81 / 2.69 | 3 844 388 |
| **Mean Teacher** | **0.854** | **0.027** | **0.841 / 0.786 / 0.926** | **12.3 / 9.8 / 4.1** | **4.06 / 2.26 / 1.24** | 3 844 388 |

### Diagnostic

Validation croisée en 5 plis par patient (66 patients) :

| Méthode | Patients bien classés |
|---|---|
| Encodeur du UNet gelé + tête | 18 / 66 = 27 % |
| Encodeur du UNet réentraîné + tête | 17 / 66 = 26 % |
| **Mesures du cœur par le UNet + ensemble de 10 réseaux** | **56 / 66 = 84.8 %** |

Toutes les figures et les tableaux sont dans `resultats/` (courbes, matrices de confusion, exemples de prédictions, mesures par maladie).

## Organisation

```
commun/                   code partagé par toutes les parties
  UNet_Base.py                      UNet (32 à 512 filtres, padding)
  medicalDataLoader.py              chargement des données, augmentation, images non annotées, pseudo-labels
  utils.py                          DiceLoss, Dice, Hausdorff, ASD, post-traitement, évaluation, figures
baseline/                 Tâche 1A
  baseline_plus.ipynb               baseline+ : 32 à 512 filtres, padding, CE + Dice, augmentation, cosinus
semi-supervised/          Tâche 1B
  pseudo_labels.ipynb               essai : pseudo-labels
  mean_teacher.ipynb                méthode retenue : Mean Teacher (réglage FINAL : entraînement + validation)
  figures.ipynb                     figures (écrites dans resultats/) et tableau des résultats
  evaluer_segmentation.py           évaluation ou prédiction en ligne de commande
classification/           Tâche 2
  classification_encodeur.ipynb     essai : encodeur du UNet + tête (réglage FREEZE)
  classification.ipynb              méthode retenue : mesures du cœur + ensemble de réseaux
  classification_utils.py           patients, paires ED/ES, mesures du cœur, modèles
  groupes.csv                       diagnostic de chaque patient (tiré de MetaData)
  evaluer_classification.py         évaluation ou prédiction en ligne de commande
resultats/                figures et tableaux du run final
```

Les notebooks et scripts chargent le code partagé depuis `commun/` (une ligne `sys.path.insert` en tête) : il faut donc garder le dépôt entier et lancer chaque notebook depuis son dossier.

## Réentraîner

Chaque notebook se lance depuis son dossier, dans cet ordre : `baseline/`, `semi-supervised/pseudo_labels`, `semi-supervised/mean_teacher` (avec `FINAL = False` puis `True`), `semi-supervised/figures`, puis `classification/`. La classification a besoin de `mean_teacher_final/last.pth`.
