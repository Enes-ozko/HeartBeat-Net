import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import os
from progressBar_Nadir import printProgressBar



def to_var(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return Variable(x)


def getTargetSegmentation(batch):
    # input is 1-channel of values between 0 and 1
    # values are as follows : 0, 0.33333334, 0.6666667 and 0.94117647
    # output is 1 channel of discrete values : 0, 1, 2 and 3

    denom = 0.33333334  # for ACDC this value
    return (batch / denom).round().long().squeeze()




def dice_per_class(pred, gt, n_classes=4):
    # pred, gt : tenseurs (B, H, W) contenant des classes 0, 1, 2, 3
    dices = []
    for c in range(1, n_classes):          # on ignore le fond (classe 0)
        p = (pred == c).float()
        g = (gt == c).float()
        inter = (p * g).sum()
        dices.append(((2 * inter + 1e-8) / (p.sum() + g.sum() + 1e-8)).item())
    return dices                            # [Dice classe 1, classe 2, classe 3]


def dice_loss_souple(logits, cible, eps=1e-6):
    """Perte Dice « souple » sur les 3 structures (cours, séances 8-9, section 9).

    - souple : on utilise les scores du softmax (pas l'argmax, non dérivable), donc le
      réseau reçoit un gradient même quand il hésite ;
    - sans le fond : Dice calculé pour chaque classe 1..3 (VD, Myo, VG) puis moyenné ;
      inclure le fond, immense, masquerait les petites structures ;
    - sommes sur tout le batch : Dice_c = 2 Σ y s / (Σ y + Σ s) ; perte = 1 - moyenne.
    logits : (N, C, H, W) sorties brutes du réseau ; cible : (N, H, W) classes 0..C-1.
    """
    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(cible, probs.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    denom = probs.sum(dims) + onehot.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice[1:].mean()


# ---------------------------------------------------------------------------------------
# FixMatch (semi-supervisé) : augmentation forte et montée progressive du poids non supervisé
# ---------------------------------------------------------------------------------------
def augmentation_forte(x, p_bruit=0.8, sigma_bruit=(0.05, 0.25), p_flou=0.5, sigma_flou=(0.1, 1.5),
                       cote_cutout=(32, 96)):
    """Vue FORTE de FixMatch, fabriquée à partir de la vue faible x (N, 1, H, W) DÉJÀ normalisée.

    - Appliquée APRÈS la normalisation : une variation linéaire de luminosité / contraste serait
      annulée par le z-score, d'où des perturbations que le z-score ne compense pas.
    - NON géométrique : chaque pixel reste à sa place, donc le pseudo-label calculé sur la vue
      faible reste aligné sur la vue forte.
    Chaque image du batch reçoit ses propres tirages :
      1. bruit gaussien (proba p_bruit), écart-type tiré dans sigma_bruit (unités du z-score) ;
      2. flou gaussien (proba p_flou), sigma tiré dans sigma_flou ;
      3. cutout (toujours, comme dans l'article FixMatch) : un carré de côté tiré dans
         cote_cutout est mis à 0 (= intensité moyenne après z-score).
    Renvoie (x_forte, garde) : garde (N, H, W) bool vaut False dans le carré du cutout ; ces
    pixels sont exclus de la perte non supervisée (le réseau ne doit pas deviner ce qu'il ne voit pas).
    """
    import torchvision.transforms.functional as TFn
    n, _, h, w = x.shape
    x = x.clone()
    garde = torch.ones(n, h, w, dtype=torch.bool, device=x.device)
    for k in range(n):
        if torch.rand(1).item() < p_bruit:
            s = sigma_bruit[0] + (sigma_bruit[1] - sigma_bruit[0]) * torch.rand(1).item()
            x[k] = x[k] + s * torch.randn_like(x[k])
        if torch.rand(1).item() < p_flou:
            s = sigma_flou[0] + (sigma_flou[1] - sigma_flou[0]) * torch.rand(1).item()
            x[k] = TFn.gaussian_blur(x[k], kernel_size=7, sigma=s)
        c = int(torch.randint(cote_cutout[0], cote_cutout[1] + 1, (1,)).item())
        y0 = int(torch.randint(0, h - c + 1, (1,)).item())
        x0 = int(torch.randint(0, w - c + 1, (1,)).item())
        x[k, :, y0:y0 + c, x0:x0 + c] = 0
        garde[k, y0:y0 + c, x0:x0 + c] = False
    return x, garde


def poids_rampup(epoque, duree):
    """Montée progressive du poids non supervisé, de 0 à 1 sur `duree` époques, puis 1.
    Même courbe que le Mean Teacher d'Enes (exp(-5 (1 - t)^2), Laine & Aila / Tarvainen) :
    au début le réseau est mauvais et ses pseudo-labels (presque tous « fond ») le tromperaient."""
    if duree <= 0 or epoque >= duree:
        return 1.0
    t = 1.0 - epoque / duree
    return float(np.exp(-5.0 * t * t))
