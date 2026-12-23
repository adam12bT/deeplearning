"""Small native-resolution RGB/effect-alpha predictor at an explicit fire anchor."""
import torch
from torch import nn


class AnchoredRGBA(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.context = nn.Sequential(nn.Conv2d(3, 16, 5, 2, 2), nn.SiLU(),
                                     nn.AdaptiveAvgPool2d(1))
        self.sky = nn.Embedding(4, 8)
        self.net = nn.Sequential(nn.Conv2d(29, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, 4, 1))

    def forward(self, background, crop, sky):
        n, _, h, w = crop.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=crop.device),
                                torch.linspace(-1, 1, w, device=crop.device), indexing='ij')
        coords = torch.stack((xx, yy))[None].expand(n, -1, -1, -1)
        context = self.context(background).expand(-1, -1, h, w)
        light = self.sky(sky)[:, :, None, None].expand(-1, -1, h, w)
        output = self.net(torch.cat((crop, coords, context, light), 1))
        return output[:, :3].tanh(), output[:, 3:4]

    def composite(self, background, crop, sky):
        rgb, logits = self(background, crop, sky)
        return torch.where(logits >= 0, rgb, crop), logits >= 0
