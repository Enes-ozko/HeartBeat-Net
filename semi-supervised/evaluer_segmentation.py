import argparse
import os
import random
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'commun'))
from UNet_Base import UNet
from medicalDataLoader import MedicalImageDataset, list_png
from utils import dice_per_class, hausdorff_per_class, asd_per_class, keep_largest_component

KAGGLE_DATA = '/kaggle/input/datasets/enesozkosar/acdc-heartbeat/Data/'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class ImageFolder(Dataset):
    def __init__(self, folder):
        self.paths = list_png(folder)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = TF.to_tensor(Image.open(self.paths[i]).convert('L'))
        return image, os.path.basename(self.paths[i])


def parse_args():
    default_data = KAGGLE_DATA if os.path.exists('/kaggle/input') else os.path.join(HERE, '..', '..', 'Data')
    parser = argparse.ArgumentParser(description='Évaluer un UNet sur la validation ou segmenter un dossier d\'images.')
    parser.add_argument('checkpoint', nargs='?', default=os.path.join(HERE, 'models', 'mean_teacher_final', 'last.pth'))
    parser.add_argument('mode', nargs='?', default='eval', choices=['eval', 'predict'])
    parser.add_argument('images', nargs='?', default=None)
    parser.add_argument('--data', default=default_data)
    parser.add_argument('--split', default='val')
    parser.add_argument('--out', default='predictions_test')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-post-process', action='store_true')
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model():
    model = UNet(num_classes=4).to(DEVICE)
    print('Paramètres : {:,}'.format(sum(p.numel() for p in model.parameters())))
    return model


def load_checkpoint(model, path):
    if not os.path.isfile(path):
        raise FileNotFoundError('Checkpoint introuvable : ' + os.path.abspath(path))
    ckpt = torch.load(path, map_location=DEVICE)
    if isinstance(ckpt, dict):
        for key in ['state_dict', 'model_state_dict', 'model']:
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    try:
        model.load_state_dict(ckpt)
    except RuntimeError as e:
        raise RuntimeError('Le checkpoint ne correspond pas à cette architecture UNet :\n' + str(e)[:500])
    model.eval()
    print('Checkpoint chargé :', path)
    return model


def build_loader(args):
    if args.mode == 'eval':
        dataset = MedicalImageDataset(args.split, os.path.join(args.data, ''), augment=False)
    else:
        dataset = ImageFolder(args.images or os.path.join(args.data, 'val', 'Img'))
    print('Images :', len(dataset))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False)


@torch.no_grad()
def predict(model, images, post_process):
    pred = model(images.to(DEVICE)).argmax(dim=1).cpu()
    return keep_largest_component(pred) if post_process else pred


def evaluate(model, loader, post_process):
    preds, targets = [], []
    for images, masks in loader:
        preds.append(predict(model, images, post_process))
        targets.append(masks)
    pred, target = torch.cat(preds), torch.cat(targets)
    dice = dice_per_class(pred, target)
    hd = hausdorff_per_class(pred, target)
    asd = asd_per_class(pred, target)
    print('Dice VD {:.3f} Myo {:.3f} VG {:.3f} | moyenne {:.3f}'.format(*dice, np.mean(dice)))
    print('Hausdorff (px) VD {:.1f} Myo {:.1f} VG {:.1f}'.format(*hd))
    print('ASD (px)       VD {:.2f} Myo {:.2f} VG {:.2f}'.format(*asd))


def save_predictions(model, loader, out_dir, post_process):
    os.makedirs(out_dir, exist_ok=True)
    for images, names in loader:
        for p, name in zip(predict(model, images, post_process), names):
            Image.fromarray((p.numpy() * 85).astype(np.uint8)).save(os.path.join(out_dir, name))
    print('Masques enregistrés dans', os.path.abspath(out_dir))


def main():
    args = parse_args()
    set_seed(args.seed)
    model = load_checkpoint(build_model(), args.checkpoint)
    loader = build_loader(args)
    post_process = not args.no_post_process
    if args.mode == 'eval':
        evaluate(model, loader, post_process)
    else:
        save_predictions(model, loader, args.out, post_process)


if __name__ == '__main__':
    main()
