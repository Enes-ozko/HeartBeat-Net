import csv
import json
import os
import shutil

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from medpy.metric.binary import hd, assd

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from unet import UNet
from tools import getTargetSegmentation, dice_per_class


N_CLASSES = 4
NOMS_CLASSES = ['fond (classe 0)', 'classe 1', 'classe 2', 'classe 3']
COULEURS_CLASSES = ['#000000', '#2a78d6', '#eb6834', '#1baf7a']
COULEUR_ERREUR = '#d55181'
COULEUR_MOYENNE = '#222222'
CMAP_CLASSES = ListedColormap(COULEURS_CLASSES)

N_DERNIERES = 10


def moyenne_dernieres_epoques(history, n=N_DERNIERES):
    d = np.asarray(history['val_dice_mean'][-n:], dtype=float)
    par_classe = np.asarray(history['val_dice'][-n:], dtype=float).mean(axis=0)
    res = {'dice_moyen_dernieres': float(d.mean()),
           'dice_ecart_type_dernieres': float(d.std()),
           'dice_dernieres_par_classe': [float(x) for x in par_classe],
           'ce_val_dernieres': float(np.mean(history['val_ce'][-n:]))}
    for cle, nom in [('val_hd_dernieres', 'hd'), ('val_asd_dernieres', 'asd')]:
        valeurs = np.asarray(history.get(cle, [])[-n:], dtype=float).reshape(-1, 3)
        classes = [_moyenne_sans_nan(valeurs[:, c]) for c in range(3)]
        res['{}_dernieres_par_classe'.format(nom)] = classes
        res['{}_moyenne_dernieres'.format(nom)] = _moyenne_sans_nan(classes)
    return res


def nom_modele(lr, prefixe='lr', seed=None):
    nom = '{}_{}'.format(prefixe, lr)
    return nom if seed is None else '{}_s{}'.format(nom, seed)


def lire_historiques(lrs, dossier_stats='Results/Statistics', prefixe='lr', seed=None):
    historiques = {}
    for lr in lrs:
        chemin = os.path.join(dossier_stats, nom_modele(lr, prefixe, seed), 'history.json')
        if not os.path.exists(chemin):
            raise FileNotFoundError("Historique introuvable : {} (lancer d'abord le balayage)".format(chemin))
        with open(chemin, encoding='utf-8') as f:
            historiques[lr] = json.load(f)
    return historiques


def ecrire_csv(lignes, colonnes, chemin):
    os.makedirs(os.path.dirname(chemin) or '.', exist_ok=True)
    with open(chemin, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=colonnes)
        w.writeheader()
        for ligne in lignes:
            w.writerow({c: ligne.get(c, '') for c in colonnes})


def _formater(v, nd=4):
    if isinstance(v, (float, np.floating)):
        return 'n/d' if np.isnan(v) else '{:.{}f}'.format(v, nd)
    return str(v)


def tableau_markdown(lignes, colonnes, entetes=None):
    entetes = entetes or colonnes
    txt = '| ' + ' | '.join(entetes) + ' |\n'
    txt += '|' + '|'.join(['---'] * len(colonnes)) + '|\n'
    for ligne in lignes:
        txt += '| ' + ' | '.join(_formater(ligne.get(c, '')) for c in colonnes) + ' |\n'
    return txt


def sauvegarder_figure(fig, chemin_png):
    os.makedirs(os.path.dirname(chemin_png) or '.', exist_ok=True)
    fig.savefig(chemin_png, dpi=300, bbox_inches='tight')
    ecrits = [chemin_png]
    chemin_pdf = os.path.splitext(chemin_png)[0] + '.pdf'
    try:
        fig.savefig(chemin_pdf, bbox_inches='tight')
        ecrits.append(chemin_pdf)
    except Exception as e:
        print("[Avertissement] PDF non enregistré ({}) : {}".format(chemin_pdf, e))
    return ecrits


def charger_validation(root_dir='./Data/', normaliser=False):
    dossier_img = os.path.join(root_dir, 'val', 'Img')
    dossier_gt = os.path.join(root_dir, 'val', 'GT')
    noms_img = sorted(os.listdir(dossier_img))
    noms_gt = sorted(os.listdir(dossier_gt))
    to_tensor = transforms.ToTensor()
    images, masques = [], []
    for n_img, n_gt in zip(noms_img, noms_gt):
        images.append(to_tensor(Image.open(os.path.join(dossier_img, n_img))))
        masques.append(to_tensor(Image.open(os.path.join(dossier_gt, n_gt)).convert('L')))
    images = torch.stack(images)
    if normaliser == 'ecretage':
        from dataset import normaliser_image
        images = torch.stack([normaliser_image(im, ecretage=True) for im in images])
    elif normaliser:
        m = images.mean(dim=(1, 2, 3), keepdim=True)
        e = images.std(dim=(1, 2, 3), keepdim=True)
        images = (images - m) / (e + 1e-6)
    masques = torch.stack(masques)
    gt = getTargetSegmentation(masques)
    if gt.dim() == 2:
        gt = gt.unsqueeze(0)
    return images, gt, noms_img


def charger_modele(chemin_poids, construire=None):
    net = construire() if construire else UNet(N_CLASSES)
    net.load_state_dict(torch.load(chemin_poids, map_location='cpu'))
    net.eval()
    return net


def compter_parametres(net):
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def predire_et_ce(net, images, gt, batch_size=8):
    somme_ce, n_pixels, preds = 0.0, 0, []
    with torch.no_grad():
        for k in range(0, images.shape[0], batch_size):
            sortie = net(images[k:k + batch_size])
            cible = gt[k:k + batch_size]
            somme_ce += torch.nn.functional.cross_entropy(sortie, cible, reduction='sum').item()
            n_pixels += cible.numel()
            preds.append(torch.argmax(sortie, dim=1))
    return torch.cat(preds), somme_ce / n_pixels


def garder_plus_grande_composante(preds, n_classes=N_CLASSES, ratio_min=None):
    from scipy import ndimage
    p_np = preds.cpu().numpy().copy()
    connexite = np.ones((3, 3), dtype=int)
    for k in range(p_np.shape[0]):
        for c in range(1, n_classes):
            etiquettes, n = ndimage.label(p_np[k] == c, structure=connexite)
            if n > 1:
                tailles = np.asarray(ndimage.sum(np.ones_like(etiquettes), etiquettes, range(1, n + 1)))
                if ratio_min is None:
                    a_enlever = [j for j in range(n) if j != int(np.argmax(tailles))]
                else:
                    a_enlever = [j for j in range(n) if tailles[j] < ratio_min * tailles.max()]
                for j in a_enlever:
                    p_np[k][etiquettes == j + 1] = 0
    return torch.from_numpy(p_np).to(preds.device)


def distances_par_classe(preds, gt, n_classes=N_CLASSES):
    p_np = preds.cpu().numpy()
    g_np = gt.cpu().numpy()
    nan = float('nan')
    res = {}
    for c in range(1, n_classes):
        d_hd, d_asd, n_pred_vide, n_gt_vide = [], [], 0, 0
        for k in range(p_np.shape[0]):
            p = p_np[k] == c
            g = g_np[k] == c
            if g.any() and p.any():
                d_hd.append(hd(p, g))
                d_asd.append(assd(p, g))
            elif g.any():
                n_pred_vide += 1
            elif p.any():
                n_gt_vide += 1
        res[c] = {'hd_moyenne': float(np.mean(d_hd)) if d_hd else nan,
                  'hd_ecart_type': float(np.std(d_hd)) if d_hd else nan,
                  'asd_moyenne': float(np.mean(d_asd)) if d_asd else nan,
                  'n_calcule': len(d_hd),
                  'n_pred_vide': n_pred_vide,
                  'n_gt_vide': n_gt_vide}
    return res


COLONNES_FINAL = ['classe', 'dice', 'hd_moyenne_px', 'hd_ecart_type_px', 'asd_moyenne_px',
                  'n_coupes_hd', 'n_pred_vide_gt_non_vide', 'n_gt_vide_pred_non_vide']
ENTETES_FINAL = ['Classe', 'Dice', 'HD moyenne (px)', 'HD écart-type (px)', 'ASD moyenne (px)',
                 'Coupes avec HD', 'Préd. vide / vérité non vide', 'Vérité vide / préd. non vide']


def _moyenne_sans_nan(valeurs):
    v = [x for x in valeurs if not np.isnan(x)]
    return float(np.mean(v)) if v else float('nan')


def calculer_metriques(preds, gt, ce, nb_parametres):
    dices = dice_per_class(preds, gt)
    dist = distances_par_classe(preds, gt)
    lignes = []
    for c in range(1, N_CLASSES):
        lignes.append({'classe': 'classe {}'.format(c),
                       'dice': float(dices[c - 1]),
                       'hd_moyenne_px': dist[c]['hd_moyenne'],
                       'hd_ecart_type_px': dist[c]['hd_ecart_type'],
                       'asd_moyenne_px': dist[c]['asd_moyenne'],
                       'n_coupes_hd': dist[c]['n_calcule'],
                       'n_pred_vide_gt_non_vide': dist[c]['n_pred_vide'],
                       'n_gt_vide_pred_non_vide': dist[c]['n_gt_vide']})
    moyenne = {'classe': 'moyenne',
               'dice': float(np.mean(dices)),
               'hd_moyenne_px': _moyenne_sans_nan([l['hd_moyenne_px'] for l in lignes]),
               'hd_ecart_type_px': '',
               'asd_moyenne_px': _moyenne_sans_nan([l['asd_moyenne_px'] for l in lignes]),
               'n_coupes_hd': sum(l['n_coupes_hd'] for l in lignes),
               'n_pred_vide_gt_non_vide': sum(l['n_pred_vide_gt_non_vide'] for l in lignes),
               'n_gt_vide_pred_non_vide': sum(l['n_gt_vide_pred_non_vide'] for l in lignes)}
    lignes.append(moyenne)
    return {'ce_moyenne': float(ce),
            'dice_moyen': moyenne['dice'],
            'hd_moyenne_px': moyenne['hd_moyenne_px'],
            'asd_moyenne_px': moyenne['asd_moyenne_px'],
            'nb_parametres': int(nb_parametres),
            'par_classe': lignes}


def figure_courbes_apprentissage(history, chemin_png, titre=None):
    n = len(history['train_loss'])
    ep = np.arange(1, n + 1)
    k = min(N_DERNIERES, n)
    fin = moyenne_dernieres_epoques(history, k)
    dices = np.asarray(history['val_dice'])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    ax.plot(ep, history['train_loss'], marker='o', linewidth=2, color=COULEURS_CLASSES[1],
            label="Perte d'entraînement (CE)")
    ax.plot(ep, history['val_ce'], marker='o', linewidth=2, color=COULEURS_CLASSES[2],
            label='CE de validation')
    ax.set_xlabel('Époque')
    ax.set_ylabel('Entropie croisée')
    ax.set_title("(a) Pertes par époque")

    ax = axes[1]
    for c in range(3):
        ax.plot(ep, dices[:, c], marker='o', linestyle='--', linewidth=1.2,
                color=COULEURS_CLASSES[c + 1], label='Classe {}'.format(c + 1))
    ax.plot(ep, history['val_dice_mean'], marker='o', linewidth=2.5, color=COULEUR_MOYENNE,
            label='Moyenne')
    ax.set_xlabel('Époque')
    ax.set_ylabel('Dice de validation')
    ax.set_ylim(0, 1)
    ax.set_title("(b) Dice de validation par époque")

    axes[0].axvspan(n - k + 0.5, n + 0.5, color='#888888', alpha=0.2,
                    label='{} dernières époques'.format(k))
    axes[1].axvspan(n - k + 0.5, n + 0.5, color='#888888', alpha=0.2,
                    label='{} dernières époques (moy. {:.3f})'.format(k, fin['dice_moyen_dernieres']))
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        if n <= 20:
            ax.set_xticks(ep)

    if titre:
        fig.suptitle(titre)
    fig.tight_layout()
    ecrits = sauvegarder_figure(fig, chemin_png)
    return fig, ecrits


def dice_par_coupe(preds, gt, n_classes=N_CLASSES):
    out = np.full(preds.shape[0], np.nan)
    for k in range(preds.shape[0]):
        valeurs = []
        for c in range(1, n_classes):
            p = preds[k] == c
            g = gt[k] == c
            if p.any() or g.any():
                inter = (p & g).sum().item()
                valeurs.append(2.0 * inter / (p.sum().item() + g.sum().item()))
        if valeurs:
            out[k] = float(np.mean(valeurs))
    return out


def choisir_coupes(dices_coupes, seed=0):
    valides = np.where(~np.isnan(dices_coupes))[0]
    if valides.size < 4:
        raise ValueError("Moins de 4 coupes valides pour la figure qualitative.")
    ordre = valides[np.argsort(dices_coupes[valides], kind='stable')]
    choix = [(int(ordre[-1]), 'meilleure'),
             (int(ordre[len(ordre) // 2]), 'médiane'),
             (int(ordre[0]), 'pire')]
    deja = {i for i, _ in choix}
    restants = [int(i) for i in valides if int(i) not in deja]
    rng = np.random.default_rng(seed)
    choix.append((int(rng.choice(restants)), 'au hasard'))
    return choix


def figure_qualitative(images, gt, preds, choix, noms, dices_coupes, chemin_png):
    n = len(choix)
    fig = plt.figure(figsize=(12, 3.3 * n + 0.6))
    sous_figs = fig.subfigures(n, 1)
    if n == 1:
        sous_figs = [sous_figs]
    titres_col = ['Image IRM', 'Vrai masque', 'Prédiction', 'Carte des erreurs']
    cmap_err = ListedColormap([COULEUR_ERREUR])

    for sf, (idx, etiquette) in zip(sous_figs, choix):
        img = images[idx, 0].cpu().numpy()
        g = gt[idx].cpu().numpy()
        p = preds[idx].cpu().numpy()
        err = np.ma.masked_where(p == g, np.ones_like(p))
        sf.suptitle('{}  —  coupe {} (Dice moyen de la coupe = {:.3f})'.format(
            os.path.basename(noms[idx]), etiquette, dices_coupes[idx]), fontsize=10)
        axes = sf.subplots(1, 4)
        axes[0].imshow(img, cmap='gray')
        axes[1].imshow(g, cmap=CMAP_CLASSES, vmin=0, vmax=N_CLASSES - 1, interpolation='nearest')
        axes[2].imshow(p, cmap=CMAP_CLASSES, vmin=0, vmax=N_CLASSES - 1, interpolation='nearest')
        axes[3].imshow(img, cmap='gray')
        axes[3].imshow(err, cmap=cmap_err, vmin=0, vmax=1, interpolation='nearest')
        for ax, t in zip(axes, titres_col):
            ax.set_title(t, fontsize=9)
            ax.axis('off')

    poignees = [Patch(facecolor=COULEURS_CLASSES[c], edgecolor='#888888', label=NOMS_CLASSES[c])
                for c in range(N_CLASSES)]
    poignees.append(Patch(facecolor=COULEUR_ERREUR, label='erreur (prédiction ≠ vérité)'))
    fig.legend(handles=poignees, loc='lower center', ncol=5, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    ecrits = sauvegarder_figure(fig, chemin_png)
    return fig, ecrits


def figure_balayage_lr(historiques, chemin_png):
    lrs = list(historiques.keys())
    fins = [moyenne_dernieres_epoques(historiques[lr]) for lr in lrs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    ax = axes[0]
    per_class = np.array([f['dice_dernieres_par_classe'] for f in fins])
    for c in range(3):
        ax.plot(lrs, per_class[:, c], marker='o', linestyle='--', linewidth=1,
                color=COULEURS_CLASSES[c + 1], label='Classe {}'.format(c + 1))
    ax.errorbar(lrs, [f['dice_moyen_dernieres'] for f in fins],
                yerr=[f['dice_ecart_type_dernieres'] for f in fins],
                marker='o', linewidth=2.5, capsize=3, color=COULEUR_MOYENNE, label='Moyenne')
    ax.set_xscale('log')
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Dice de validation\n(moy. des {} dernières époques)".format(N_DERNIERES))
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("(a) Dice de fin d'entraînement selon le lr")

    ax = axes[1]
    cmap = plt.cm.viridis
    for k, lr in enumerate(lrs):
        y = historiques[lr]['val_dice_mean']
        ax.plot(np.arange(1, len(y) + 1), y, color=cmap(k / max(len(lrs) - 1, 1)),
                label='lr = {}'.format(lr))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Époque")
    ax.set_ylabel("Dice moyen de validation")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("(b) Évolution du Dice de validation")

    fig.tight_layout()
    ecrits = sauvegarder_figure(fig, chemin_png)
    return fig, ecrits


DOSSIER_STATS = os.path.join('Results', 'Statistics')
DOSSIER_FIGURES = os.path.join('Results', 'Figures')


def evaluer_entrainement(nom, history, images, gt, noms, construire=None,
                         dossier_modeles='models', figures=True, seed=0):
    net = charger_modele(os.path.join(dossier_modeles, nom, 'last_model'), construire)
    preds, ce = predire_et_ce(net, images, gt)
    m = calculer_metriques(preds, gt, ce, compter_parametres(net))
    m.update(moyenne_dernieres_epoques(history))
    m.update({'nom': nom,
              'lr': history.get('lr'),
              'n_epoques': len(history['train_loss']),
              'dice_derniere_epoque_history': float(history['val_dice_mean'][-1])})

    os.makedirs(os.path.join(DOSSIER_STATS, nom), exist_ok=True)
    with open(os.path.join(DOSSIER_STATS, nom, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(m, f, indent=2, ensure_ascii=False)

    if figures:
        dossier = os.path.join(DOSSIER_FIGURES, nom)
        fig, _ = figure_courbes_apprentissage(
            history, os.path.join(dossier, 'learning_curves.png'), titre=nom)
        plt.close(fig)
        dices_coupes = dice_par_coupe(preds, gt)
        choix = choisir_coupes(dices_coupes, seed=seed)
        fig, _ = figure_qualitative(images, gt, preds, choix, noms, dices_coupes,
                                    os.path.join(dossier, 'qualitative.png'))
        plt.close(fig)
    return m


def lire_metriques(nom):
    chemin = os.path.join(DOSSIER_STATS, nom, 'metrics.json')
    if not os.path.exists(chemin):
        return None
    with open(chemin, encoding='utf-8') as f:
        return json.load(f)


def copier_figures(nom, dossier_resultats='Results', suffixe=''):
    copies = []
    for src, dst in [('learning_curves', 'fig_learning_curves'), ('qualitative', 'fig_qualitative')]:
        for ext in ('.png', '.pdf'):
            s = os.path.join(DOSSIER_FIGURES, nom, src + ext)
            if os.path.exists(s):
                d = os.path.join(dossier_resultats, dst + suffixe + ext)
                shutil.copyfile(s, d)
                copies.append(d)
    return copies


MODELES_PAR_DEFAUT = [
    {'nom': 'Baseline', 'tag': 'baseline', 'prefixe': 'lr', 'construire': lambda: UNet(N_CLASSES)},
]

COLONNES_COMPARAISON = ['lr', 'modele', 'dice_moyen_dernieres', 'dice_ecart_type_dernieres',
                        'ce_val_dernieres', 'hd_moyenne_dernieres', 'asd_moyenne_dernieres',
                        'nb_parametres']
ENTETES_COMPARAISON = ['lr', 'Modèle', 'Dice moyen', 'Dice écart-type', 'CE moyenne',
                       'Hausdorff moyen (px)', 'ASD moyenne (px)', 'Nb paramètres']


def tableau_comparatif(lrs, modeles=None):
    modeles = modeles or MODELES_PAR_DEFAUT
    nan = float('nan')
    lignes = []
    for lr in lrs:
        for m in modeles:
            met = lire_metriques(nom_modele(lr, m['prefixe']))
            if met is None:
                print("[Avertissement] pas de metrics.json pour {} (lr = {})".format(m['nom'], lr))
                met = {'dice_moyen_dernieres': nan, 'dice_ecart_type_dernieres': nan,
                       'ce_val_dernieres': nan, 'hd_moyenne_dernieres': nan,
                       'asd_moyenne_dernieres': nan,
                       'nb_parametres': compter_parametres(m['construire']())}
            ligne = {c: met[c] for c in COLONNES_COMPARAISON[2:]}
            ligne.update({'lr': lr, 'modele': m['nom']})
            lignes.append(ligne)
    return lignes


NOMS_STRUCTURES = ['VD (classe 1)', 'Myo (classe 2)', 'VG (classe 3)']
METRIQUES_VARIANTES = ['dice_moyen_dernieres', 'ce_val_dernieres', 'hd_moyenne_dernieres',
                       'asd_moyenne_dernieres']
ENTETES_METRIQUES = ['Dice moyen', 'CE moyenne', 'Hausdorff moyen (px)', 'ASD moyenne (px)']
COLONNES_VARIANTES = (['variante', 'lr', 'n_seeds']
                      + [c for k in METRIQUES_VARIANTES for c in (k, k + '_std')]
                      + ['nb_parametres'])
COLONNES_PAR_SEED = ['variante', 'lr', 'seed'] + METRIQUES_VARIANTES
COLONNES_PAR_CLASSE = ['variante', 'structure', 'dice', 'dice_std', 'hd_px', 'hd_px_std',
                       'asd_px', 'asd_px_std']


def _moy_std(valeurs):
    v = [x for x in valeurs if not np.isnan(x)]
    if not v:
        return float('nan'), float('nan')
    return float(np.mean(v)), float(np.std(v))


def agreger_seeds(variantes, lrs, seeds):
    lignes, par_seed = [], []
    for v in variantes:
        for lr in ([v['lr']] if 'lr' in v else lrs):
            mets = []
            for s in seeds:
                m = lire_metriques(nom_modele(lr, v['prefixe'], s))
                if m is not None:
                    mets.append(m)
                    par_seed.append(dict({k: m[k] for k in METRIQUES_VARIANTES},
                                         variante=v['nom'], lr=lr, seed=s))
            ligne = {'variante': v['nom'], 'lr': lr, 'n_seeds': len(mets),
                     'nb_parametres': mets[0]['nb_parametres'] if mets else float('nan')}
            for k in METRIQUES_VARIANTES:
                ligne[k], ligne[k + '_std'] = _moy_std([m[k] for m in mets])
            lignes.append(ligne)
    return lignes, par_seed


def tableau_variantes_markdown(lignes):
    txt = '| Variante | lr | Seeds | ' + ' | '.join(ENTETES_METRIQUES) + ' | Nb paramètres |\n'
    txt += '|' + '|'.join(['---'] * (len(ENTETES_METRIQUES) + 4)) + '|\n'
    for l in lignes:
        cases = []
        for k in METRIQUES_VARIANTES:
            nd = 4 if k in ('dice_moyen_dernieres', 'ce_val_dernieres') else 2
            cases.append('n/d' if np.isnan(l[k]) else
                         '{:.{n}f} ± {:.{n}f}'.format(l[k], l[k + '_std'], n=nd))
        txt += '| {} | {} | {} | {} | {} |\n'.format(l['variante'], l['lr'], l['n_seeds'],
                                                     ' | '.join(cases), _formater(l['nb_parametres']))
    return txt


def tableau_par_classe(variantes, lr, seeds):
    lignes = []
    for v in variantes:
        mets = [m for m in (lire_metriques(nom_modele(v.get('lr', lr), v['prefixe'], s)) for s in seeds) if m]
        if not mets:
            continue
        for c, nom_c in enumerate(NOMS_STRUCTURES):
            ligne = {'variante': v['nom'], 'structure': nom_c}
            for cle, col in [('dice_dernieres_par_classe', 'dice'), ('hd_dernieres_par_classe', 'hd_px'),
                             ('asd_dernieres_par_classe', 'asd_px')]:
                ligne[col], ligne[col + '_std'] = _moy_std([m[cle][c] for m in mets])
            lignes.append(ligne)
    return lignes


def figure_comparaison_variantes(courbes, chemin_png):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cmap = plt.cm.viridis
    for k, (nom, hists) in enumerate(courbes.items()):
        couleur = cmap(k / max(len(courbes) - 1, 1))
        for ax, cle in zip(axes, ['val_dice_mean', 'val_ce']):
            n = min(len(h[cle]) for h in hists)
            y = np.array([h[cle][:n] for h in hists], dtype=float)
            ep = np.arange(1, n + 1)
            ax.plot(ep, y.mean(axis=0), color=couleur, linewidth=1.8,
                    label='{} ({} seed{})'.format(nom, len(hists), 's' if len(hists) > 1 else ''))
            if len(hists) > 1:
                ax.fill_between(ep, y.mean(axis=0) - y.std(axis=0), y.mean(axis=0) + y.std(axis=0),
                                color=couleur, alpha=0.2)
    axes[0].set_ylabel('Dice moyen de validation')
    axes[0].set_ylim(0, 1)
    axes[0].set_title('(a) Dice de validation par époque')
    axes[1].set_ylabel('CE de validation')
    axes[1].set_title('(b) CE de validation par époque')
    for ax in axes:
        ax.set_xlabel('Époque')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, sauvegarder_figure(fig, chemin_png)
