"""CIFAR-adapted ResNets (3x3 stride-1 stem, no max-pool, 100-class head).

Every model carries `model.arch` (a plain dict) so checkpoints can rebuild
physically pruned networks (per-block intermediate widths in `mid_channels`).
"""
import copy

import torch.nn as nn

ARCHS = {
    "teacher": dict(layers=[3, 4, 6, 3], widths=[64, 128, 256, 512]),   # ResNet-34
    "student": dict(layers=[2, 2, 2, 2], widths=[32, 64, 128, 256]),   # ResNet-18, base width 32
}


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, mid_ch=None):
        super().__init__()
        mid = mid_ch or out_ch
        self.conv1 = nn.Conv2d(in_ch, mid, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act1 = nn.ReLU(inplace=True)          # a module, so tests can hook it
        self.conv2 = nn.Conv2d(mid, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:          # projection shortcut
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + self.shortcut(x))


class CifarResNet(nn.Module):
    def __init__(self, layers, widths, num_classes=100, mid_channels=None):
        super().__init__()
        n_blocks = sum(layers)
        mids = list(mid_channels) if mid_channels else [None] * n_blocks
        assert len(mids) == n_blocks
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        stages, in_ch, b = [], widths[0], 0
        for s, (n, w) in enumerate(zip(layers, widths)):
            blocks = []
            for i in range(n):
                stride = 2 if (s > 0 and i == 0) else 1
                blocks.append(BasicBlock(in_ch, w, stride, mids[b]))
                in_ch, b = w, b + 1
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[-1], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def blocks(self):
        return [m for m in self.modules() if isinstance(m, BasicBlock)]

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.pool(x).flatten(1))


def build_model(arch):
    """arch: 'teacher' | 'student' | dict(layers, widths, mid_channels=None)."""
    a = copy.deepcopy(ARCHS[arch] if isinstance(arch, str) else arch)
    a.setdefault("mid_channels", None)
    model = CifarResNet(a["layers"], a["widths"], mid_channels=a["mid_channels"])
    model.arch = a
    return model
