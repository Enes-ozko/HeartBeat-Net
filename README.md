# HeartBeat-Net

Projet MTI865 (challenge ACDC).

- **Tâche 1 (segmentation)** : on segmente le ventricule droit (VD), le myocarde (Myo) et le ventricule gauche (VG). On utilise un UNet entraîné en semi-supervisé avec **Mean Teacher**.
- **Tâche 2 (diagnostic)** : on prédit le groupe du patient (NOR, MINF, DCM, HCM, RV). Le UNet de la tâche 1 mesure le cœur, puis un petit réseau donne le diagnostic.

## Ce qu'il y a dans le dossier

| Fichier | Rôle |
|---|---|
| `commun/UNet_Base.py` | définition du modèle (classe `UNet`) |
| `commun/medicalDataLoader.py` | chargement des images |
| `commun/utils.py` | perte Dice, métriques (Dice, Hausdorff, ASD), post-traitement |
| `semi-supervised/models/mean_teacher_final/last.pth` | **checkpoint de notre modèle de segmentation** |
| `semi-supervised/evaluer_segmentation.py` | script pour tester la segmentation |
| `classification/models/classifier.pth` | checkpoint du diagnostic |
| `classification/evaluer_classification.py` | script pour tester le diagnostic |
| `classification/classification_utils.py` | calcul des mesures du cœur et classifieur |
| `classification/groupes.csv` | vrai diagnostic des patients d'entraînement |
| `notebooks_entrainement/` | nos 3 notebooks d'entraînement (baseline+, Mean Teacher, classification) |

## Installation

Mettre le dossier des données `Data/` à côté de `HeartBeat-Net/`, puis :

```bash
cd HeartBeat-Net
pip install -r requirements.txt
```

On a testé avec Python 3.11 et torch 2.9.1. Ça marche sur CPU et sur GPU.

## Charger le modèle

Depuis le dossier `HeartBeat-Net/` :

```python
import sys, torch
sys.path.insert(0, 'commun')
from UNet_Base import UNet

model = UNet(num_classes=4)
model.load_state_dict(torch.load('semi-supervised/models/mean_teacher_final/last.pth', map_location='cpu'))
model.eval()
```

L'image d'entrée est en niveaux de gris, convertie avec `to_tensor` (valeurs entre 0 et 1). La sortie a 4 classes : 0 fond, 1 VD, 2 myocarde, 3 VG (`argmax` sur la dimension 1).

## Lancer les tests

**Segmentation** :

```bash
cd semi-supervised
python3 evaluer_segmentation.py models/mean_teacher_final/last.pth predict <dossier_des_images>
```

Ça écrit un masque PNG par image dans `semi-supervised/predictions_test/` (valeurs 0, 85, 170, 255, même nom que l'image).
Avec `eval` à la place de `predict`, le script calcule Dice, Hausdorff et ASD sur `Data/val`.

**Diagnostic** :

```bash
cd classification
python3 evaluer_classification.py ../semi-supervised/models/mean_teacher_final/last.pth models/classifier.pth predict <dossier_des_images>
```

Les images doivent s'appeler `patientXXX_YY_ZZ.png`, avec les instants ED et ES de chaque patient. Ça écrit `classification/predictions_diagnostic.csv` (patient, groupe prédit, confiance).

## Nos résultats

### Segmentation (validation, 74 images)

| Méthode | Dice moyen | Dice VD / Myo / VG | Hausdorff (px) VD / Myo / VG | ASD (px) VD / Myo / VG |
|---|---|---|---|---|
| Supervisé seul (baseline+) | 0.818 | 0.807 / 0.754 / 0.897 | 15.1 / 10.4 / 5.6 | 4.71 / 2.50 / 1.73 |
| **Mean Teacher** | **0.854** | **0.841 / 0.786 / 0.926** | **12.3 / 9.8 / 4.1** | **4.06 / 2.26 / 1.24** |

Mean Teacher est meilleur sur toutes les mesures grâce aux 1 004 images sans annotation. Le myocarde reste le plus dur à segmenter.

### Diagnostic (66 patients, validation croisée en 5 plis)

| Méthode | Bien classés | Exactitude |
|---|---|---|
| Encodeur du UNet gelé + tête | 18 / 66 | 27 % |
| Encodeur du UNet réentraîné + tête | 17 / 66 | 26 % |
| **Mesures du cœur + 10 petits réseaux** | **56 / 66** | **84.8 %** |

Rappel par groupe : NOR 15/15, MINF 10/15, DCM 11/12, HCM 13/16, RV 7/8.

### Remarque

Pour les résultats ci-dessus, le modèle est entraîné sur le train seul. Le checkpoint rendu a ensuite été réentraîné avec la même recette sur train + validation. Si vous lancez `eval` avec lui, il donne donc un score trop élevé (Dice ≈ 0.95, 66/66), parce qu'il a déjà vu ces images.
