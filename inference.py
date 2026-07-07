import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models, transforms
from torchvision.models import MobileNet_V3_Large_Weights

from PIL import Image


# =========================================================
# HELPERS
# =========================================================

def cba(in_ch, out_ch, k=1, s=1, p=0, g=1, act=True):
    layers = [
        nn.Conv2d(
            in_ch,
            out_ch,
            k,
            s,
            p,
            groups=g,
            bias=False
        ),
        nn.BatchNorm2d(out_ch)
    ]

    if act:
        layers.append(nn.Hardswish(inplace=True))

    return nn.Sequential(*layers)


class DropPath(nn.Module):

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):

        if not self.training or self.p == 0:
            return x

        keep = 1.0 - self.p

        shape = (x.size(0),) + (1,) * (x.ndim - 1)

        return (
            x
            * torch.bernoulli(
                torch.full(shape, keep, device=x.device)
            )
            / keep
        )


# =========================================================
# GeM Pooling
# =========================================================

class GeM(nn.Module):

    def __init__(self, ch, p_init=3.0, eps=1e-6):
        super().__init__()

        self.p = nn.Parameter(
            torch.full((1, ch, 1, 1), p_init)
        )

        self.eps = eps

    def forward(self, x):

        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            (x.size(-2), x.size(-1))
        ).pow(1.0 / self.p).flatten(1)


# =========================================================
# CBAM
# =========================================================

class CBAM(nn.Module):

    def __init__(self, ch, r=8):

        super().__init__()

        mid = max(ch // r, 8)

        self.ch_mlp = nn.Sequential(
            nn.Linear(ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, ch, bias=False)
        )

        self.spa = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.BatchNorm2d(1)
        )

    def forward(self, x):

        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))

        ch_w = torch.sigmoid(
            self.ch_mlp(avg) +
            self.ch_mlp(mx)
        )

        x = x * ch_w.unsqueeze(-1).unsqueeze(-1)

        spa_w = torch.sigmoid(
            self.spa(
                torch.cat(
                    [
                        x.mean(1, keepdim=True),
                        x.amax(1, keepdim=True)
                    ],
                    dim=1
                )
            )
        )

        return x * spa_w


# =========================================================
# IRF Block
# =========================================================

class IRFBlock(nn.Module):

    def __init__(
        self,
        ch,
        expand=4,
        drop_path=0.0
    ):

        super().__init__()

        mid = ch * expand

        self.pw_exp = cba(ch, mid)

        self.dw5 = nn.Conv2d(
            mid,
            mid,
            5,
            padding=2,
            groups=mid,
            bias=False
        )

        self.bn_dw = nn.BatchNorm2d(mid)

        self.act_dw = nn.Hardswish(inplace=True)

        self.pw_proj = cba(
            mid,
            ch,
            act=False
        )

        self.cbam = CBAM(ch)

        self.drop = DropPath(drop_path)

        self.act_out = nn.Hardswish(inplace=True)

    def forward(self, x):

        y = self.pw_exp(x)

        y = self.act_dw(
            self.bn_dw(
                self.dw5(y)
            )
        )

        y = self.cbam(
            self.pw_proj(y)
        )

        return self.act_out(
            x + self.drop(y)
        )


# =========================================================
# BiFPN
# =========================================================

class BiFPNNode(nn.Module):

    def __init__(self, ch, n=2, r=8):

        super().__init__()

        self.w = nn.Parameter(torch.ones(n))

        self.dw = nn.Conv2d(
            ch,
            ch,
            3,
            padding=1,
            groups=ch,
            bias=False
        )

        self.pw = nn.Conv2d(
            ch,
            ch,
            1,
            bias=False
        )

        self.bn = nn.BatchNorm2d(ch)

        self.act = nn.Hardswish(inplace=True)

        mid = max(ch // r, 8)

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, feats):

        w = F.relu(self.w) + 1e-4
        w = w / w.sum()

        fuse = sum(
            wi * f
            for wi, f in zip(w, feats)
        )

        out = self.act(
            self.bn(
                self.pw(
                    self.dw(fuse)
                )
            )
        )

        return out * self.se(out).unsqueeze(-1).unsqueeze(-1)


class BiFPN(nn.Module):

    def __init__(
        self,
        in_ch_list,
        neck_ch=128
    ):

        super().__init__()

        self.lat = nn.ModuleList(
            [
                cba(c, neck_ch)
                for c in in_ch_list
            ]
        )

        self.td_p4 = BiFPNNode(neck_ch, 2)
        self.td_p3 = BiFPNNode(neck_ch, 2)

        self.bu_p4 = BiFPNNode(neck_ch, 3)
        self.bu_p5 = BiFPNNode(neck_ch, 2)

    def forward(self, feats):

        p3, p4, p5 = [
            lat(f)
            for lat, f in zip(
                self.lat,
                feats
            )
        ]

        p4_td = self.td_p4([
            p4,
            F.interpolate(
                p5,
                size=p4.shape[-2:],
                mode="nearest"
            )
        ])

        p3_td = self.td_p3([
            p3,
            F.interpolate(
                p4_td,
                size=p3.shape[-2:],
                mode="nearest"
            )
        ])

        return p3_td


# =========================================================
# DermLiteNet V2
# =========================================================

class DermLiteNet_V2(nn.Module):

    _TAP = {
        4: 0,
        12: 1,
        16: 2
    }

    _TAP_CH = [
        40,
        112,
        960
    ]

    def __init__(
        self,
        num_classes=2,
        neck_ch=128,
        drop_path=0.08,
        dropout=0.35
    ):

        super().__init__()

        bb = models.mobilenet_v3_large(
            weights=None
        )

        self.features = bb.features

        self.neck = BiFPN(
            self._TAP_CH,
            neck_ch
        )

        self.irf1 = IRFBlock(
            neck_ch,
            drop_path=drop_path
        )

        self.irf2 = IRFBlock(
            neck_ch,
            drop_path=drop_path
        )

        self.cbam = CBAM(neck_ch)

        self.gem = GeM(neck_ch)

        self.head = nn.Sequential(
            nn.Linear(neck_ch, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        feats = [None, None, None]

        for i, block in enumerate(self.features):

            x = block(x)

            if i in self._TAP:
                feats[self._TAP[i]] = x

        x = self.neck(feats)

        x = self.irf1(x)

        x = self.irf2(x)

        x = self.cbam(x)

        x = self.gem(x)

        return self.head(x)


# =========================================================
# MODEL LOAD
# =========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

CLASS_NAMES = [
    "Benign",
    "Melanoma"
]

model = DermLiteNet_V2(
    num_classes=2,
    neck_ch=128,
    drop_path=0.08,
    dropout=0.35
)

model.load_state_dict(
    torch.load(
        "model/DermLiteNet-2016.pth",
        map_location=DEVICE
    )
)

model.to(DEVICE)

model.eval()


# =========================================================
# IMAGE TRANSFORM
# =========================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image)

        probs = torch.softmax(
            outputs,
            dim=1
        )

        confidence, pred = torch.max(
            probs,
            dim=1
        )

    predicted_class = CLASS_NAMES[
        pred.item()
    ]

    return {
        "class": predicted_class,
        "confidence": round(
            confidence.item() * 100,
            2
        )
    }