import argparse
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'commun'))
from UNet_Base import UNet
from classification_utils import CLASSES, load_groups, find_scans, heart_features, FeatureClassifier

KAGGLE_DATA = '/kaggle/input/datasets/enesozkosar/acdc-heartbeat/Data/'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
N_FEATURES = 10
HIDDEN = 32


def parse_args():
    default_data = KAGGLE_DATA if os.path.exists('/kaggle/input') else os.path.join(HERE, '..', '..', 'Data')
    parser = argparse.ArgumentParser(description='Diagnostic des patients à partir de la segmentation du UNet.')
    parser.add_argument('unet', nargs='?', default=os.path.join(HERE, '..', 'semi-supervised', 'models', 'mean_teacher_final', 'last.pth'))
    parser.add_argument('classifier', nargs='?', default=os.path.join(HERE, 'models', 'classifier.pth'))
    parser.add_argument('mode', nargs='?', default='eval', choices=['eval', 'predict'])
    parser.add_argument('images', nargs='?', default=None)
    parser.add_argument('--data', default=default_data)
    parser.add_argument('--groups', default=os.path.join(HERE, 'groupes.csv'))
    parser.add_argument('--out', default='predictions_diagnostic.csv')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_checkpoint(path, weights_only=True):
    if not os.path.isfile(path):
        raise FileNotFoundError('Checkpoint introuvable : ' + os.path.abspath(path))
    return torch.load(path, map_location=DEVICE, weights_only=weights_only)


def build_models(n_classifiers):
    unet = UNet(num_classes=4).to(DEVICE)
    classifiers = [FeatureClassifier(N_FEATURES, HIDDEN).to(DEVICE) for _ in range(n_classifiers)]
    n_unet = sum(p.numel() for p in unet.parameters())
    n_clf = sum(p.numel() for c in classifiers for p in c.parameters())
    print('Paramètres : UNet {:,} + {} classifieurs {:,}'.format(n_unet, n_classifiers, n_clf))
    return unet, classifiers


def load_checkpoints(unet, classifiers, unet_ckpt, clf_ckpt):
    state = unet_ckpt
    if isinstance(state, dict) and isinstance(state.get('state_dict'), dict):
        state = state['state_dict']
    try:
        unet.load_state_dict(state)
        for c, s in zip(classifiers, clf_ckpt['models']):
            c.load_state_dict(s)
    except RuntimeError as e:
        raise RuntimeError('Un checkpoint ne correspond pas à l\'architecture :\n' + str(e)[:500])
    unet.eval()
    for c in classifiers:
        c.eval()
    return unet, classifiers


def load_patients(args):
    if args.images:
        img_dirs = [args.images]
    else:
        img_dirs = [os.path.join(args.data, 'train', 'Img'), os.path.join(args.data, 'train', 'Img-Unlabeled')]
    scans = find_scans([d for d in img_dirs if os.path.isdir(d)])
    scans = {p: s for p, s in scans.items() if len(s) == 2}
    print('Patients avec ED et ES :', len(scans))
    return scans


@torch.no_grad()
def classify(unet, classifiers, clf_ckpt, scans):
    patients = sorted(scans)
    X = np.array([heart_features(unet, scans[p], DEVICE) for p in patients])
    x = torch.tensor((X - clf_ckpt['mean']) / clf_ckpt['std'], dtype=torch.float32, device=DEVICE)
    probs = torch.stack([torch.softmax(c(x), dim=1) for c in classifiers]).mean(dim=0).cpu()
    return patients, probs


def evaluate(patients, probs, groups_csv):
    pred = probs.argmax(dim=1).numpy()
    groups = load_groups(groups_csv)
    known = [i for i, p in enumerate(patients) if p in groups]
    y = np.array([groups[patients[i]] for i in known])
    good = (pred[known] == y).sum()
    print('Bien classés : {} / {} = {:.3f}'.format(good, len(known), good / len(known)))
    for c, name in enumerate(CLASSES):
        if (y == c).any():
            print('{:<5} rappel {:.2f}'.format(name, (pred[known][y == c] == c).mean()))


def save_predictions(patients, probs, out_csv):
    pred = probs.argmax(dim=1).numpy()
    with open(out_csv, 'w') as f:
        f.write('patient,groupe,confiance\n')
        for p, k, pr in zip(patients, pred, probs):
            f.write('{},{},{:.2f}\n'.format(p, CLASSES[k], pr[k].item()))
    print('Diagnostics enregistrés dans', os.path.abspath(out_csv))


def main():
    args = parse_args()
    set_seed(args.seed)
    unet_ckpt = read_checkpoint(args.unet)
    clf_ckpt = read_checkpoint(args.classifier, weights_only=False)
    unet, classifiers = build_models(len(clf_ckpt['models']))
    unet, classifiers = load_checkpoints(unet, classifiers, unet_ckpt, clf_ckpt)
    scans = load_patients(args)
    patients, probs = classify(unet, classifiers, clf_ckpt, scans)
    if args.mode == 'eval':
        evaluate(patients, probs, args.groups)
    else:
        save_predictions(patients, probs, args.out)


if __name__ == '__main__':
    main()
