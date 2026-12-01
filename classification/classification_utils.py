import os

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'commun'))
from utils import keep_largest_component

CLASSES = ['NOR', 'MINF', 'DCM', 'HCM', 'RV']
FEATURES = ['VG ED', 'VG ES', 'VD ED', 'VD ES', 'Myo ED', 'Myo ES', 'FE VG', 'FE VD', 'VD/VG', 'Myo/VG']


def load_groups(csv_path):
    groups = {}
    for line in open(csv_path).read().split()[1:]:
        patient, group = line.split(',')
        groups[int(patient)] = CLASSES.index(group)
    return groups


def find_scans(folders):
    scans = {}
    for folder in folders:
        for f in os.listdir(folder):
            if f.endswith('.png'):
                patient, phase, z = f[:-4].split('_')
                scans.setdefault(int(patient[7:]), {}).setdefault(int(phase), {})[int(z)] = os.path.join(folder, f)
    return scans


@torch.no_grad()
def volumes(unet, paths, device):
    images = torch.stack([TF.to_tensor(Image.open(p).convert('L')) for p in paths])
    pred = keep_largest_component(unet(images.to(device)).argmax(dim=1).cpu())
    return [(pred == c).sum().item() for c in [1, 2, 3]]


def heart_features(unet, scan, device):
    ed, es = sorted(scan)
    vd_ed, myo_ed, vg_ed = volumes(unet, list(scan[ed].values()), device)
    vd_es, myo_es, vg_es = volumes(unet, list(scan[es].values()), device)
    vg_ed, vd_ed = max(vg_ed, 1), max(vd_ed, 1)
    return [vg_ed, vg_es, vd_ed, vd_es, myo_ed, myo_es,
            (vg_ed - vg_es) / vg_ed, (vd_ed - vd_es) / vd_ed, vd_ed / vg_ed, myo_ed / vg_ed]


class FeatureClassifier(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, len(CLASSES)),
        )

    def forward(self, x):
        return self.net(x)
