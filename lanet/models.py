import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class SEBlock(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(ch // reduction, 4)
        self.fc1 = nn.Linear(ch, hidden)
        self.fc2 = nn.Linear(hidden, ch)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s[:, :, None, None]


class ECABlock(nn.Module):
    def __init__(self, ch, k=3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3))
        y = self.conv(y.unsqueeze(1)).squeeze(1)
        return x * torch.sigmoid(y)[:, :, None, None]


class CBAM(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        hidden = max(ch // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Linear(ch, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, ch)
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        x = x * w[:, :, None, None]
        avg2 = x.mean(dim=1, keepdim=True)
        mx2 = x.amax(dim=1, keepdim=True)
        w2 = torch.sigmoid(self.spatial(torch.cat([avg2, mx2], dim=1)))
        return x * w2


def make_attention(kind: str, ch: int) -> nn.Module:
    kind = (kind or "none").lower()
    if kind == "none":
        return nn.Identity()
    if kind == "se":
        return SEBlock(ch)
    if kind == "eca":
        return ECABlock(ch)
    if kind == "cbam":
        return CBAM(ch)
    raise ValueError(f"unknown attention: {kind}")


class ASPPLite(nn.Module):
    def __init__(self, in_ch, out_ch=128, rates=(2, 4)):
        super().__init__()
        self.b0 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU()
        )
        self.dilated = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.SiLU(),
                )
                for r in rates
            ]
        )
        self.gp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.SiLU(),
        )
        n_branch = 2 + len(rates)
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch * n_branch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        outs = [self.b0(x)]
        outs += [b(x) for b in self.dilated]
        outs.append(F.interpolate(self.gp(x), size=(h, w), mode="bilinear", align_corners=False))
        return self.proj(torch.cat(outs, dim=1))


class MSFEM(nn.Module):
    def __init__(self, c3, c4, out_ch=128, attn="cbam", c2=None):
        super().__init__()
        self.f2 = None
        if c2 is not None:
            self.f2 = nn.Sequential(
                nn.Conv2d(c2, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU()
            )
        self.f3 = nn.Sequential(
            nn.Conv2d(c3, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU()
        )
        self.f4 = nn.Sequential(
            nn.Conv2d(c4, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU()
        )
        in_ch = out_ch * (3 if c2 is not None else 2)
        self.aspp = ASPPLite(in_ch, out_ch)
        self.attn = make_attention(attn, out_ch)

    def forward(self, f3, f4, f2=None):
        a = self.f3(f3)
        b = self.f4(f4)
        b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        parts = [a, b]
        if self.f2 is not None and f2 is not None:
            c = self.f2(f2)
            if c.shape[-2:] != a.shape[-2:]:
                c = F.avg_pool2d(c, 2) if c.shape[-2] == 2 * a.shape[-2] and c.shape[-1] == 2 * a.shape[-1] else c
                if c.shape[-2:] != a.shape[-2:]:
                    c = F.interpolate(c, size=a.shape[-2:], mode="bilinear", align_corners=False)
            parts.append(c)
        y = self.aspp(torch.cat(parts, dim=1))
        return self.attn(y)


class MSANet(nn.Module):
    def __init__(
        self,
        backbone="mobilenetv3_large_100",
        num_classes=7,
        pretrained=True,
        attn="cbam",
        use_ms=True,
        ms_stage2=False,
        ms_channels=128,
        dropout=0.2,
        head="linear",
    ):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        chs = self.backbone.feature_info.channels()
        self.use_ms = use_ms
        self.ms_stage2 = bool(ms_stage2)
        self.ms_channels = ms_channels

        if use_ms:
            c2 = chs[-3] if self.ms_stage2 and len(chs) >= 3 else None
            self.fem = MSFEM(chs[-2], chs[-1], out_ch=ms_channels, attn=attn, c2=c2)
        else:
            self.single = nn.Sequential(
                nn.Conv2d(chs[-1], ms_channels, 1, bias=False),
                nn.BatchNorm2d(ms_channels),
                nn.SiLU(),
                make_attention(attn, ms_channels),
            )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head_type = (head or "linear").lower()
        if self.head_type == "cosine":
            self.fc = nn.Linear(ms_channels, num_classes, bias=False)
            self.scale = nn.Parameter(torch.tensor(16.0))
        else:
            self.fc = nn.Linear(ms_channels, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        if self.use_ms:
            f2 = feats[-3] if self.ms_stage2 else None
            y = self.fem(feats[-2], feats[-1], f2)
        else:
            y = self.single(feats[-1])
        f = self.drop(self.pool(y).flatten(1))
        if self.head_type == "cosine":
            fn = F.normalize(f, dim=1)
            wn = F.normalize(self.fc.weight, dim=1)
            return self.scale * (fn @ wn.t())
        return self.fc(f)


def build_model(cfg: dict) -> nn.Module:
    name = cfg.get("model", "msa_net")
    num_classes = int(cfg.get("num_classes", 7))
    pretrained = bool(cfg.get("pretrained", True))
    if name == "msa_net":
        return MSANet(
            backbone=cfg.get("backbone", "mobilenetv3_large_100"),
            num_classes=num_classes,
            pretrained=pretrained,
            attn=cfg.get("attn", "cbam"),
            use_ms=bool(cfg.get("use_ms", True)),
            ms_stage2=bool(cfg.get("ms_stage2", False)),
            ms_channels=int(cfg.get("ms_channels", 128)),
            dropout=float(cfg.get("dropout", 0.2)),
            head=cfg.get("head", "linear"),
        )
    return timm.create_model(
        name, pretrained=pretrained, num_classes=num_classes, drop_rate=float(cfg.get("dropout", 0.2))
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: nn.Module, img_size: int = 224) -> float:
    try:
        from thop import profile

        x = torch.randn(1, 3, img_size, img_size)
        flops, _ = profile(model, inputs=(x,), verbose=False)
        return flops / 1e9
    except Exception:
        return float("nan")
