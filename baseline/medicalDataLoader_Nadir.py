from __future__ import print_function, division
import os
import torch
import pandas as pd
from skimage import io, transform
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from PIL import Image, ImageOps, ImageEnhance
from random import random, randint
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

# Ignore warnings
import warnings

import pdb

warnings.filterwarnings("ignore")


PERCENTILES_ECRETAGE = (0.01, 0.99)


def normaliser_image(img, ecretage=False):
    """Normalisation de l'intensité PAR IMAGE (z-score) : x' = (x - moyenne) / écart-type.

    Les IRM n'ont pas la même échelle d'intensité d'un patient à l'autre (moyenne de 12 à 65
    selon les images) : on ramène chaque image à moyenne 0 et écart-type 1 (cours, intra S5
    « normaliser par image/volume »). Moyenne et écart-type sont ceux de CETTE image : la même
    opération s'applique au train, à la validation et au test. Le masque n'est jamais touché.

    ecretage=True (V4b) : AVANT le z-score, les intensités sont ramenées entre les percentiles
    1 et 99 de l'image. Quelques pixels très brillants (graisse, artefacts) gonflent sinon
    l'écart-type et écrasent le contraste du reste (myocarde contre sang).
    """
    if ecretage:
        bas, haut = torch.quantile(img.flatten().float(), torch.tensor(PERCENTILES_ECRETAGE))
        img = img.clamp(bas.item(), haut.item())
    return (img - img.mean()) / (img.std() + 1e-6)


def _normaliser_selon(img, normalize):
    """normalize : False (rien), True (z-score), 'ecretage' (écrêtage 1-99 % puis z-score)."""
    if not normalize:
        return img
    return normaliser_image(img, ecretage=(normalize == 'ecretage'))


def make_dataset(root, mode):
    assert mode in ['train','val', 'test']
    items = []

    if mode == 'train':
        train_img_path = os.path.join(root, 'train', 'Img')
        train_mask_path = os.path.join(root, 'train', 'GT')

        images = os.listdir(train_img_path)
        labels = os.listdir(train_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(train_img_path, it_im), os.path.join(train_mask_path, it_gt))
            items.append(item)


    elif mode == 'val':
        val_img_path = os.path.join(root, 'val', 'Img')
        val_mask_path = os.path.join(root, 'val', 'GT')

        images = os.listdir(val_img_path)
        labels = os.listdir(val_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(val_img_path, it_im), os.path.join(val_mask_path, it_gt))
            items.append(item)
    else:
        test_img_path = os.path.join(root, 'test', 'Img')
        test_mask_path = os.path.join(root, 'test', 'GT')

        images = os.listdir(test_img_path)
        labels = os.listdir(test_mask_path)

        images.sort()
        labels.sort()

        for it_im, it_gt in zip(images, labels):
            item = (os.path.join(test_img_path, it_im), os.path.join(test_mask_path, it_gt))
            items.append(item)

    return items


class MedicalImageDataset(Dataset):
    """Face Landmarks dataset."""

    def __init__(self, mode, root_dir, transform=None, mask_transform=None, augment=False, equalize=False,
                 normalize=False):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.imgs = make_dataset(root_dir, mode)
        self.augmentation = augment
        self.equalize = equalize
        self.normalize = normalize      # False / True (z-score par image) / 'ecretage' (écrêtage + z-score)
        self.mode = mode

    def __len__(self):
        return len(self.imgs)

    def augment(self, img, mask):
        """Augmentation anatomiquement plausible (V1), chaque transformation avec proba 0.5.

        PAS de retournements (flips) : ils mettraient le ventricule droit du mauvais côté du
        gauche, une image impossible en IRM cardiaque (constat d'Enes, essai du 16/11).
        - rotation de -30° à +30° ;
        - zoom de 0.9 à 1.1 et translation de -10 à +10 pixels ;
        - luminosité et contraste de 0.8 à 1.2 (image seulement).
        Géométrie : interpolation bilinéaire pour l'image, plus proche voisin pour le masque
        (les valeurs 0 / 85 / 170 / 255 restent exactes) ; les zones ajoutées valent 0 (fond).
        mask=None : image seule (images non annotées de FixMatch), mêmes tirages au hasard.
        """
        if random() > 0.5:
            angle = random() * 60 - 30
            img = img.rotate(angle, resample=Image.BILINEAR)
            if mask is not None:
                mask = mask.rotate(angle, resample=Image.NEAREST)
        if random() > 0.5:
            zoom = 0.9 + random() * 0.2
            decalage = [randint(-10, 10), randint(-10, 10)]
            img = TF.affine(img, angle=0, translate=decalage, scale=zoom, shear=0,
                            interpolation=InterpolationMode.BILINEAR)
            if mask is not None:
                mask = TF.affine(mask, angle=0, translate=decalage, scale=zoom, shear=0,
                                 interpolation=InterpolationMode.NEAREST)
        if random() > 0.5:
            img = ImageEnhance.Brightness(img).enhance(0.8 + random() * 0.4)
            img = ImageEnhance.Contrast(img).enhance(0.8 + random() * 0.4)
        return img, mask

    def __getitem__(self, index):
        img_path, mask_path = self.imgs[index]
        img = Image.open(img_path)
        mask = Image.open(mask_path).convert('L')

        if self.equalize:
            img = ImageOps.equalize(img)

        if self.augmentation:
            img, mask = self.augment(img, mask)

        if self.transform:
            img = self.transform(img)
            mask = self.mask_transform(mask)

        img = _normaliser_selon(img, self.normalize)

        return [img, mask, img_path]


class UnlabeledImageDataset(MedicalImageDataset):
    """Images NON annotées (train/Img-Unlabeled, 1004 coupes) pour FixMatch.

    Renvoie la « vue faible » : la même augmentation que les images annotées (augment=True),
    puis la même normalisation. La vue forte est fabriquée ensuite sur le GPU à partir de
    cette vue faible (utils_Nadir.augmentation_forte), donc les deux vues restent alignées
    pixel à pixel et le pseudo-label de la vue faible vaut pour la vue forte.
    """

    def __init__(self, root_dir, transform=None, augment=False, normalize=False):
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = None
        dossier = os.path.join(root_dir, 'train', 'Img-Unlabeled')
        self.imgs = [os.path.join(dossier, f) for f in sorted(os.listdir(dossier)) if f.endswith('.png')]
        self.augmentation = augment
        self.equalize = False
        self.normalize = normalize
        self.mode = 'unlabeled'

    def __getitem__(self, index):
        img = Image.open(self.imgs[index])
        if self.augmentation:
            img, _ = self.augment(img, None)
        if self.transform:
            img = self.transform(img)
        return _normaliser_selon(img, self.normalize)