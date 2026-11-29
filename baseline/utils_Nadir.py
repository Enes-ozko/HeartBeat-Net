import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision
import os
import skimage.transform as skiTransf
from progressBar_Nadir import printProgressBar
import scipy.io as sio
import pdb
import time
from os.path import isfile, join
import statistics
from PIL import Image
from medpy.metric.binary import dc, hd, asd, assd
import scipy.spatial

# from scipy.spatial.distance import directed_hausdorff


labels = {0: 'Background', 1: 'Foreground'}


def computeDSC(pred, gt):
    dscAll = []
    pdb.set_trace()
    for i_b in range(pred.shape[0]):
        pred_id = pred[i_b, 1, :]
        gt_id = gt[i_b, 0, :]
        dscAll.append(dc(pred_id.cpu().data.numpy(), gt_id.cpu().data.numpy()))

    DSC = np.asarray(dscAll)

    return DSC.mean()


def getImageImageList(imagesFolder):
    if os.path.exists(imagesFolder):
        imageNames = [f for f in os.listdir(imagesFolder) if isfile(join(imagesFolder, f))]

    imageNames.sort()

    return imageNames


def to_var(x):
    if torch.cuda.is_available():
        x = x.cuda()
    return Variable(x)


def DicesToDice(Dices):
    sums = Dices.sum(dim=0)
    return (2 * sums[0] + 1e-8) / (sums[1] + 1e-8)


def predToSegmentation(pred):
    Max = pred.max(dim=1, keepdim=True)[0]
    x = pred / Max
    # pdb.set_trace()
    return (x == 1).float()


def getTargetSegmentation(batch):
    # input is 1-channel of values between 0 and 1
    # values are as follows : 0, 0.33333334, 0.6666667 and 0.94117647
    # output is 1 channel of discrete values : 0, 1, 2 and 3

    denom = 0.33333334  # for ACDC this value
    return (batch / denom).round().long().squeeze()


from scipy import ndimage


def inference(net, img_batch, modelName, epoch):
    total = len(img_batch)
    net.eval()

    softMax = nn.Softmax().cuda()
    CE_loss = nn.CrossEntropyLoss().cuda()

    losses = []
    for i, data in enumerate(img_batch):

        printProgressBar(i, total, prefix="[Inference] Getting segmentations...", length=30)
        images, labels, img_names = data

        images = to_var(images)
        labels = to_var(labels)

        net_predictions = net(images)
        segmentation_classes = getTargetSegmentation(labels)
        CE_loss_value = CE_loss(net_predictions, segmentation_classes)
        losses.append(CE_loss_value.cpu().data.numpy())
        pred_y = softMax(net_predictions)
        masks = torch.argmax(pred_y, dim=1)

        path = os.path.join('./Results/Images/', modelName, str(epoch))

        if not os.path.exists(path):
            os.makedirs(path)

        torchvision.utils.save_image(
            torch.cat([images.data, labels.data, masks.view(labels.shape[0], 1, 256, 256).data / 3.0]),
            os.path.join(path, str(i) + '.png'), padding=0)

    printProgressBar(total, total, done="[Inference] Segmentation Done !")
    

    losses = np.asarray(losses)

    return losses.mean()


class MaskToTensor(object):
    def __call__(self, img):
        return torch.from_numpy(np.array(img, dtype=np.int32)).float()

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


# ---------------------------------------------------------------------------
# Mean Teacher : perturbation des images non annotées (même méthode que le Mean Teacher d'Enes)
# ---------------------------------------------------------------------------
# Enes perturbe des images brutes dans [0, 1] : contraste x[0.8, 1.2], décalage de luminosité ±0.1,
# bruit gaussien d'écart-type 0.03. Nos images sont déjà normalisées (z-score par image), où une unité
# vaut l'écart-type de l'image, environ 0.175 en intensité brute (médiane sur les images, après écrêtage).
# On garde donc la même force de perturbation en divisant le décalage et le bruit par 0.175 :
# décalage ±0.57, bruit 0.17 (le contraste, multiplicatif, ne change pas).
ECART_TYPE_BRUT = 0.175


def perturbation_mt(x, contraste=(0.8, 1.2), decalage=0.1 / ECART_TYPE_BRUT, sigma_bruit=0.03 / ECART_TYPE_BRUT):
    """Perturbation aléatoire, différente pour chaque image du batch : contraste, luminosité, bruit."""
    n = x.size(0)
    c = torch.empty(n, 1, 1, 1, device=x.device).uniform_(*contraste)
    b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(-decalage, decalage)
    return x * c + b + torch.randn_like(x) * sigma_bruit
