"""Shared model + dataset code (needs torch)."""
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models

from augment import augment_clip

HEADS = ("frame_mean", "lstm", "lstm_attn",
         # Revision heads (camera-ready). They separate normalisation, recurrence and readout:
         "frame_mean_ln",  # frame_mean + LayerNorm before dropout/linear, as in the recurrent heads
         "lstm_mean",      # LSTM, mean of all outputs (recurrence without the final-step readout)
         "attn_frames")    # attention pooling directly over frame features (readout without recurrence)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def load_ready(path):
    df = pd.read_csv(path)
    df["ok"] = df["ok"].astype(str).str.lower().eq("true")
    return df[df.ok].reset_index(drop=True)


class ClipDataset(Dataset):
    """Returns (uint8 tensor (T,3,H,W), label float, row index). Normalisation happens on the GPU."""

    def __init__(self, df, crop_root, train=False, shuffle_frames=False, seed=0):
        self.df, self.root, self.train, self.shuf, self.seed = df.reset_index(drop=True), crop_root, train, shuffle_frames, seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        arr = np.load(os.path.join(self.root, r["crop_path"]))
        if self.train:
            # Draw from the seeded Torch RNG so a clip receives a new, reproducible
            # augmentation on each visit, including when num_workers=0.
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 32, (1,)).item()))
            arr = augment_clip(arr, rng)
        if self.shuf:  # evaluation-time temporal ablation: destroy frame order, deterministic per video
            arr = arr[np.random.default_rng(self.seed + i).permutation(len(arr))]
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)
        return x, torch.tensor(float(r["label"])), i


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def normalize(x):
    x = x.float() / 255.0
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


class VideoDetector(nn.Module):
    """ResNeXt-50 (ImageNet) per-frame features -> temporal head -> one logit (P(fake) = sigmoid).
       frame_mean : mean of frame features            (no temporal modelling; the key baseline)
       lstm       : 1-layer LSTM (batch_first=True), last hidden state
       lstm_attn  : 1-layer LSTM + attention pooling over time (the DeepSight design)"""

    def __init__(self, head="lstm_attn", pretrained=True, hidden=512, dropout=0.4, backbone="resnext50"):
        super().__init__()
        assert head in HEADS and backbone in ("resnext50", "resnet18")
        if backbone == "resnext50":
            w = models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2 if pretrained else None
            base, feat = models.resnext50_32x4d(weights=w), 2048
        else:  # low-compute option for small GPUs
            w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            base, feat = models.resnet18(weights=w), 512
        self.backbone = nn.Sequential(*list(base.children())[:-1])  # ... avgpool -> (N,feat,1,1)
        self.head = head
        if head == "frame_mean":
            self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, 1))
        elif head == "frame_mean_ln":
            self.fc = nn.Sequential(nn.LayerNorm(feat), nn.Dropout(dropout), nn.Linear(feat, 1))
        elif head == "attn_frames":
            # same additive scoring form as lstm_attn (256 intermediate units), applied to f_t
            self.attn = nn.Sequential(nn.Linear(feat, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1))
            self.fc = nn.Sequential(nn.LayerNorm(feat), nn.Dropout(dropout), nn.Linear(feat, 1))
        else:
            self.lstm = nn.LSTM(feat, hidden, batch_first=True)
            if head == "lstm_attn":
                self.attn = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1))
            self.fc = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):  # x: (B,T,3,H,W) normalised
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1)).flatten(1).view(B, T, -1)
        if self.head in ("frame_mean", "frame_mean_ln"):
            z = f.mean(1)
        elif self.head == "attn_frames":
            f = f.float()
            z = (f * torch.softmax(self.attn(f), dim=1)).sum(1)
        else:
            with torch.autocast(device_type="cuda", enabled=False):
                o, _ = self.lstm(f.float())
            if self.head == "lstm_attn":
                z = (o * torch.softmax(self.attn(o), dim=1)).sum(1)
            elif self.head == "lstm_mean":
                z = o.mean(1)
            else:
                z = o[:, -1]
        return self.fc(z).squeeze(-1)


@torch.no_grad()
def predict(model, loader, device, amp=True):
    model.eval()
    ps, ids = [], []
    for x, _, i in loader:
        x = normalize(x.to(device, non_blocking=True))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logit = model(x)
        ps.append(torch.sigmoid(logit.float()).cpu().numpy())
        ids.append(i.numpy())
    return np.concatenate(ids), np.concatenate(ps)
