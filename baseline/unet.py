import torch.nn.init as init
import torch.nn.functional as F
import math

import torch
import torch.nn.functional as F
from torch import nn


def initialize_weights(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal(module.weight)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()


def _conv_bn_relu(in_channels, out_channels, padding):
    """Convolution 3x3 -> BatchNorm -> ReLU.
    padding=1 garde la taille de la carte (cours : P = (F-1)/2) ; padding=0 la réduit de 2 px."""
    return [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)]


class _EncoderBlock(nn.Module):
    """Un niveau de l'encodeur : 1 (ou 2 si double_conv) conv 3x3 + BN + ReLU, [dropout], max pooling 2x2."""

    def __init__(self, in_channels, out_channels, dropout=False, padding=0, double_conv=False):
        super(_EncoderBlock, self).__init__()
        layers = _conv_bn_relu(in_channels, out_channels, padding)
        if double_conv:
            layers += _conv_bn_relu(out_channels, out_channels, padding)
        if dropout:
            layers.append(nn.Dropout())
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.encode = nn.Sequential(*layers)

    def forward(self, x):
        return self.encode(x)


class _DecoderBlock(nn.Module):
    """Un niveau du décodeur : 1 (ou 2 si double_conv) conv 3x3 + BN + ReLU, puis convolution
    transposée 2x2 de pas 2 (agrandissement x2 appris)."""

    def __init__(self, in_channels, middle_channels, out_channels, padding=0, double_conv=False):
        super(_DecoderBlock, self).__init__()
        layers = _conv_bn_relu(in_channels, middle_channels, padding)
        if double_conv:
            layers += _conv_bn_relu(middle_channels, middle_channels, padding)
        layers.append(nn.ConvTranspose2d(middle_channels, out_channels, kernel_size=2, stride=2))
        self.decode = nn.Sequential(*layers)

    def forward(self, x):
        return self.decode(x)


class UNet(nn.Module):
    """UNet de départ, rendu configurable pour l'étude d'ablation (V3, V4, V5).

    - largeur    : multiplie le nombre de filtres de chaque couche (1 = UNet de départ :
                   4 -> 8 -> 16 -> 32 filtres, ~60 k paramètres ; 8 = 32 -> 64 -> 128 -> 256,
                   comme le UNet de la baseline+, ~3,8 M paramètres) ;
    - padding    : True = padding de 1 dans toutes les convolutions 3x3 : les cartes gardent
                   leur taille, la sortie est alignée pixel à pixel sur l'image (sans padding,
                   les cartes rétrécissent et sont ré-étirées par interpolation) ;
    - double_conv: True = 2 convolutions 3x3 par niveau (UNet original) au lieu d'une.
    Les valeurs par défaut reproduisent exactement le réseau d'origine (mêmes poids chargeables).
    """

    def __init__(self, num_classes, largeur=1, padding=False, double_conv=False):
        super(UNet, self).__init__()
        p = 1 if padding else 0
        c1, c2, c3, c4, c5 = [k * largeur for k in (4, 8, 16, 32, 64)]
        opts = dict(padding=p, double_conv=double_conv)
        self.enc1 = _EncoderBlock(1, c1, **opts)
        self.enc2 = _EncoderBlock(c1, c2, **opts)
        self.enc3 = _EncoderBlock(c2, c3, **opts)
        self.enc4 = _EncoderBlock(c3, c4, dropout=True, **opts)
        self.center = _DecoderBlock(c4, c5, c4, **opts)
        self.dec4 = _DecoderBlock(2 * c4, c4, c3, **opts)
        self.dec3 = _DecoderBlock(2 * c3, c3, c2, **opts)
        self.dec2 = _DecoderBlock(2 * c2, c2, c1, **opts)
        self.dec1 = nn.Sequential(*(_conv_bn_relu(2 * c1, c1, p) + _conv_bn_relu(c1, c1, p)))
        self.final = nn.Conv2d(c1, num_classes, kernel_size=1)
        initialize_weights(self)

    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(enc1)
        enc3 = self.enc3(enc2)
        enc4 = self.enc4(enc3)
        center = self.center(enc4)
        dec4 = self.dec4(torch.cat([center, F.interpolate(enc4, center.size()[2:], mode='bilinear')], 1))
        dec3 = self.dec3(torch.cat([dec4, F.interpolate(enc3, dec4.size()[2:], mode='bilinear')], 1))
        dec2 = self.dec2(torch.cat([dec3, F.interpolate(enc2, dec3.size()[2:], mode='bilinear')], 1))
        dec1 = self.dec1(torch.cat([dec2, F.interpolate(enc1, dec2.size()[2:], mode='bilinear')], 1))
        final = self.final(dec1)

        return F.interpolate(final, x.size()[2:], mode='bilinear')
