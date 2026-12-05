"""
SRNet (Boroumand, Chen & Fridrich, "Deep Residual Network for Steganalysis of
Digital Images", IEEE TIFS 14(5), 2019), faithful PyTorch re-implementation.

This is the deep detector called for in Appendix C (item 2). Training to a real
detection error needs a GPU and a large paired cover/stego set (BOSSbase /
ALASKA#2); see train_srnet.py. The implementation is verified here by an overfit
sanity check (train_srnet.py sanity), which is NOT a steganalysis result.
"""
import torch
import torch.nn as nn


class Type1(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return torch.relu(self.bn(self.conv(x)))


class Type2(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return x + y


class Type3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.pool = nn.AvgPool2d(3, stride=2, padding=1)
        self.sconv = nn.Conv2d(cin, cout, 1, stride=2, bias=False)
        self.sbn = nn.BatchNorm2d(cout)

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.pool(self.bn2(self.conv2(y)))
        s = self.sbn(self.sconv(x))
        return y + s


class Type4(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return y.mean(dim=(2, 3))             # global average pool


class SRNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=2):
        super().__init__()
        self.l1 = Type1(in_ch, 64)
        self.l2 = Type1(64, 16)
        self.t2 = nn.Sequential(*[Type2(16) for _ in range(5)])
        self.t3a = Type3(16, 16)
        self.t3b = Type3(16, 64)
        self.t3c = Type3(64, 128)
        self.t3d = Type3(128, 256)
        self.l12 = Type4(256, 512)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x):
        x = self.l2(self.l1(x))
        x = self.t2(x)
        x = self.t3d(self.t3c(self.t3b(self.t3a(x))))
        x = self.l12(x)
        return self.fc(x)


if __name__ == "__main__":
    m = SRNet()
    n = sum(p.numel() for p in m.parameters())
    x = torch.randn(2, 1, 256, 256)
    y = m(x)
    print(f"SRNet parameters: {n:,}")
    print(f"forward {tuple(x.shape)} -> {tuple(y.shape)}")
