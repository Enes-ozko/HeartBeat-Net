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

import warnings


warnings.filterwarnings("ignore")


PERCENTILES_ECRETAGE = (0.01, 0.99)


def normaliser_image(img, ecretage=False):
    if ecretage:
        bas, haut = torch.quantile(img.flatten().float(), torch.tensor(PERCENTILES_ECRETAGE))
        img = img.clamp(bas.item(), haut.item())
    return (img - img.mean()) / (img.std() + 1e-6)


def _normaliser_selon(img, normalize):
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

    def __init__(self, mode, root_dir, transform=None, mask_transform=None, augment=False, equalize=False,
                 normalize=False):
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = mask_transform
        self.imgs = make_dataset(root_dir, mode)
        self.augmentation = augment
        self.equalize = equalize
        self.normalize = normalize
        self.mode = mode

    def __len__(self):
        return len(self.imgs)

    def augment(self, img, mask):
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
