"""
Train a visual-tampering CNN forensics model on doctor-wise splits.

Designed specifically for ablation studies alongside the rule engine:
  - Rules handle: unregistered_reg_no, dose_tampered, future_date
  - Visual CNN handles: pasted_text_edit (with ELA + noise residual),
    missing_stamp_sign, and/or stamp_mismatch.

Supports three forensic input modes:
  - rgb     : standard RGB image
  - ela     : JPEG Error Level Analysis map (highlights pasted/resaved regions)
  - rgb_ela : [grayscale, ELA luminance, high-pass noise residual] 3-channel stack

Supports offline-friendly `small_cnn` as well as `resnet18` / `efficientnet_b0`
(use `--pretrained` if you want ImageNet weights downloaded).

Usage:
    # 1. Create doctor-wise visual splits first
    python make_splits.py --dataset dataset --out splits_visual --visual-only

    # 2. Train ResNet18 or SmallCNN with ELA + noise residuals
    python train_forensics_cnn.py --dataset dataset --splits splits_visual \
        --arch resnet18 --mode rgb_ela --epochs 15 --out models/resnet18_ela

    # 3. Optionally evaluate on a separate-seed test dataset
    python train_forensics_cnn.py --dataset dataset --splits splits_visual \
        --arch resnet18 --mode rgb_ela --epochs 15 \
        --external-test test_dataset --out models/resnet18_ela
"""
import argparse
import csv
import io
import json
import os
import random
import time
from collections import Counter

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ela(pil_img: Image.Image, quality: int = 90, amplify: float = 12.0) -> np.ndarray:
    """Compute JPEG Error Level Analysis RGB map (uint8)."""
    rgb = pil_img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(rgb, dtype=np.float32) - np.asarray(resaved, dtype=np.float32))
    return np.clip(diff * amplify, 0, 255).astype(np.uint8)


def compute_noise_residual(gray_u8: np.ndarray) -> np.ndarray:
    """Simple high-pass SRM-style noise residual emphasizing local edits (uint8)."""
    g = gray_u8.astype(np.float32)
    smooth = cv2.GaussianBlur(g, (3, 3), 0.8)
    resid = (g - smooth) * 6.0 + 128.0
    return np.clip(resid, 0, 255).astype(np.uint8)


def to_forensics_image(pil_img: Image.Image, mode: str, ela_quality: int = 90) -> Image.Image:
    if mode == "rgb":
        return pil_img.convert("RGB")
    if mode == "ela":
        return Image.fromarray(compute_ela(pil_img, quality=ela_quality))
    if mode == "rgb_ela":
        rgb_np = np.asarray(pil_img.convert("RGB"))
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
        ela_rgb = compute_ela(pil_img, quality=ela_quality)
        ela_gray = cv2.cvtColor(ela_rgb, cv2.COLOR_RGB2GRAY)
        resid = compute_noise_residual(gray)
        stacked = np.stack([gray, ela_gray, resid], axis=-1)
        return Image.fromarray(stacked)
    raise ValueError(f"Unsupported input mode: {mode}")


class PrescriptionForensicsDataset(Dataset):
    def __init__(self, csv_path: str, img_root: str, mode: str = "rgb_ela",
                 img_size: int = 256, train: bool = False, allowed_fakes=None,
                 ela_quality: int = 90):
        self.img_root = img_root
        self.mode = mode
        self.ela_quality = ela_quality
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.DictReader(f))

        self.rows = []
        for r in raw_rows:
            if not r.get("file") or r.get("label") not in ("real", "fake"):
                continue
            if allowed_fakes is not None and r["label"] == "fake" and r.get("fake_type") not in allowed_fakes:
                continue
            self.rows.append(r)

        tfms = [transforms.Resize((img_size, img_size))]
        if train:
            tfms.append(transforms.RandomAffine(degrees=2, translate=(0.02, 0.02), scale=(0.97, 1.03)))
            if mode == "rgb":
                tfms.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))
        tfms.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.transform = transforms.Compose(tfms)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = os.path.join(self.img_root, row["file"])
        with Image.open(path) as im:
            f_img = to_forensics_image(im.convert("RGB"), self.mode, ela_quality=self.ela_quality)
        x = self.transform(f_img)
        y = 1.0 if row["label"] == "fake" else 0.0
        return x, torch.tensor(y, dtype=torch.float32), row.get("fake_type", "none")


class SmallForensicsCNN(nn.Module):
    """Lightweight offline-ready CNN baseline for CPU or GPU."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(-1)


def build_model(arch: str, pretrained: bool = False) -> nn.Module:
    if arch == "small_cnn":
        return SmallForensicsCNN()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, 1))
        return net
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, 1))
        return net
    raise ValueError(f"Unknown arch: {arch}")


def compute_metrics(y_true, y_prob, ftypes, threshold: float = 0.5):
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    y_pred = (y_prob >= threshold).astype(np.int32)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    n = max(1, len(y_true))
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    # Optional PR-AUC / ROC-AUC via scikit-learn.
    pr_auc = roc_auc = None
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        if len(set(y_true.tolist())) > 1:
            pr_auc = round(float(average_precision_score(y_true, y_prob)), 4)
            roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
    except Exception:
        pass

    per_type_tot = Counter()
    per_type_det = Counter()
    for yt, yp, ft in zip(y_true, y_pred, ftypes):
        if yt == 1:
            per_type_tot[ft] += 1
            if yp == 1:
                per_type_det[ft] += 1

    per_type = {
        ft: {
            "detected": per_type_det[ft],
            "total": per_type_tot[ft],
            "recall": round(per_type_det[ft] / per_type_tot[ft], 4) if per_type_tot[ft] else 0.0,
        }
        for ft in sorted(per_type_tot.keys())
    }
    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "precision_fake": round(prec, 4),
        "recall_fake": round(rec, 4),
        "f1_fake": round(f1, 4),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "per_fake_type": per_type,
    }


@torch.no_grad()
def evaluate_loader(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    n_items = 0
    y_true, y_prob, ftypes = [], [], []
    for x, y, ft in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        if logits.ndim == 0:
            logits = logits.unsqueeze(0)
        probs = torch.sigmoid(logits).cpu().numpy().tolist()
        total_loss += float(loss.item()) * len(y)
        n_items += len(y)
        y_true.extend(y.cpu().numpy().tolist())
        y_prob.extend(probs)
        ftypes.extend(list(ft))
    metrics = compute_metrics(y_true, y_prob, ftypes)
    metrics["loss"] = round(total_loss / max(1, n_items), 4)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train CNN forensics model on doctor-wise splits.")
    ap.add_argument("--dataset", default="dataset", help="Training dataset root directory.")
    ap.add_argument("--splits", default="splits_visual", help="Dir with train.csv, val.csv, test.csv.")
    ap.add_argument("--arch", choices=["small_cnn", "resnet18", "efficientnet_b0"], default="small_cnn")
    ap.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights (requires internet/cache).")
    ap.add_argument("--mode", choices=["rgb", "ela", "rgb_ela"], default="rgb_ela")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ela-quality", type=int, default=90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/forensics_cnn", help="Output dir for checkpoint & metrics.")
    ap.add_argument("--external-test", default="", help="Optional separate-seed test dataset folder.")
    ap.add_argument(
        "--fake-types",
        default="",
        help="Optional comma-separated fake types filter for external test / splits.",
    )
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    allowed_fakes = None
    if args.fake_types.strip():
        allowed_fakes = {x.strip() for x in args.fake_types.split(",") if x.strip()}

    train_ds = PrescriptionForensicsDataset(
        os.path.join(args.splits, "train.csv"), args.dataset,
        mode=args.mode, img_size=args.img_size, train=True,
        allowed_fakes=allowed_fakes, ela_quality=args.ela_quality,
    )
    val_ds = PrescriptionForensicsDataset(
        os.path.join(args.splits, "val.csv"), args.dataset,
        mode=args.mode, img_size=args.img_size, train=False,
        allowed_fakes=allowed_fakes, ela_quality=args.ela_quality,
    )
    test_ds = PrescriptionForensicsDataset(
        os.path.join(args.splits, "test.csv"), args.dataset,
        mode=args.mode, img_size=args.img_size, train=False,
        allowed_fakes=allowed_fakes, ela_quality=args.ela_quality,
    )

    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        raise ValueError(f"Empty split detected: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    # Balance positive/negative classes using training split only (no leakage!).
    n_pos = sum(1 for r in train_ds.rows if r["label"] == "fake")
    n_neg = len(train_ds.rows) - n_pos
    pos_weight = torch.tensor([n_neg / max(1, n_pos)], dtype=torch.float32, device=device)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(args.arch, pretrained=args.pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    print(f"Device={device} | arch={args.arch} | mode={args.mode} | size={args.img_size}")
    print(f"Train={len(train_ds)} (real={n_neg}, fake={n_pos}, pos_weight={pos_weight.item():.2f}) | Val={len(val_ds)} | Test={len(test_ds)}")

    best_val_f1 = -1.0
    best_path = os.path.join(args.out, "best_model.pt")
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)
        val_m = evaluate_loader(model, val_loader, device, criterion)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val": val_m})
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_m['loss']:.4f} | val_acc={val_m['accuracy']:.2%} | "
            f"val_f1={val_m['f1_fake']:.2%}"
        )

        if val_m["f1_fake"] >= best_val_f1:
            best_val_f1 = val_m["f1_fake"]
            torch.save({
                "arch": args.arch,
                "mode": args.mode,
                "img_size": args.img_size,
                "ela_quality": args.ela_quality,
                "state_dict": model.state_dict(),
                "best_val_f1": best_val_f1,
                "epoch": epoch,
            }, best_path)

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    test_m = evaluate_loader(model, test_loader, device, criterion)

    report = {
        "config": vars(args),
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "best_epoch": ckpt["epoch"],
        "best_val_f1": ckpt["best_val_f1"],
        "train_counts": {"real": n_neg, "fake": n_pos},
        "test_metrics": test_m,
        "history": history,
    }

    if args.external_test:
        ext_labels = os.path.join(args.external_test, "labels.csv")
        if os.path.isfile(ext_labels):
            ext_ds = PrescriptionForensicsDataset(
                ext_labels, args.external_test,
                mode=args.mode, img_size=args.img_size, train=False,
                allowed_fakes=allowed_fakes, ela_quality=args.ela_quality,
            )
            ext_loader = DataLoader(ext_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            ext_m = evaluate_loader(model, ext_loader, device, criterion)
            report["external_test_metrics"] = ext_m
            print(f"\nExternal test ({args.external_test}): acc={ext_m['accuracy']:.2%} | f1={ext_m['f1_fake']:.2%} | cm={ext_m['confusion_matrix']}")

    metrics_path = os.path.join(args.out, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nTest (best epoch {ckpt['epoch']}): acc={test_m['accuracy']:.2%} | prec={test_m['precision_fake']:.2%} | rec={test_m['recall_fake']:.2%} | f1={test_m['f1_fake']:.2%}")
    print(f"Confusion: {test_m['confusion_matrix']}")
    print(f"Per fake_type: {test_m['per_fake_type']}")
    print(f"Saved: {best_path}, {metrics_path}")


if __name__ == "__main__":
    main()
