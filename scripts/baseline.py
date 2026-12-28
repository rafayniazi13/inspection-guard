"""PatchCore baseline on one VisA category.

The decision threshold is set on normal training images that are held out
from the memory bank. Test images are used only to report results.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


class ImageList(Dataset):
    def __init__(self, root, paths, size):
        self.root = root
        self.paths = paths
        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize((size, size), antialias=True),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.root / self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def read_split(root, category):
    with open(root / "split_csv" / "1cls.csv", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["object"] == category]
    if not rows:
        raise SystemExit(f"No rows for category '{category}' in 1cls.csv")
    train = sorted(r["image"] for r in rows if r["split"] == "train" and r["label"] == "normal")
    test = sorted((r["image"], int(r["label"] != "normal")) for r in rows if r["split"] == "test")
    return train, test


def score(model, loader, device):
    scores, seconds = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            output = model(batch)
            value = output.pred_score.item()
            seconds.append(time.perf_counter() - start)
            scores.append(value)
    return np.array(scores), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/visa"))
    parser.add_argument("--category", default="pcb1")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--coreset", type=float, default=0.01)
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--false-reject-target", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, test = read_split(args.data, args.category)
    shuffled = train.copy()
    random.shuffle(shuffled)
    held_out = int(len(shuffled) * args.holdout)
    calibration, memory = shuffled[:held_out], shuffled[held_out:]
    print(f"device={device} memory={len(memory)} calibration={len(calibration)} test={len(test)}")

    def loader(paths, batch_size):
        return DataLoader(ImageList(args.data, paths, args.size), batch_size=batch_size, num_workers=2)

    model = PatchcoreModel(backbone="resnet18", layers=["layer2", "layer3"]).to(device)

    start = time.perf_counter()
    model.train()
    model.feature_extractor.eval()
    with torch.no_grad():
        for batch in loader(memory, args.batch_size):
            model(batch.to(device))
    print("features extracted, selecting coreset (this is the slow part)")
    model.subsample_embedding(args.coreset)
    fit_seconds = time.perf_counter() - start
    model.eval()

    calibration_scores, _ = score(model, loader(calibration, 1), device)
    threshold = float(np.quantile(calibration_scores, 1 - args.false_reject_target))

    test_scores, seconds = score(model, loader([p for p, _ in test], 1), device)
    labels = np.array([label for _, label in test])
    rejected = test_scores > threshold
    defects, normals = int((labels == 1).sum()), int((labels == 0).sum())
    missed = int(((labels == 1) & ~rejected).sum())
    false_rejects = int(((labels == 0) & rejected).sum())

    results = {
        "category": args.category,
        "backbone": "resnet18",
        "image_size": args.size,
        "coreset_ratio": args.coreset,
        "seed": args.seed,
        "memory_images": len(memory),
        "calibration_images": len(calibration),
        "memory_bank_patches": int(model.memory_bank.shape[0]),
        "false_reject_target": args.false_reject_target,
        "threshold": threshold,
        "image_auroc": float(roc_auc_score(labels, test_scores)),
        "missed_defects": f"{missed}/{defects}",
        "false_rejects": f"{false_rejects}/{normals}",
        "fit_seconds": round(fit_seconds, 1),
        "median_inference_ms": round(float(np.median(seconds[5:] or seconds)) * 1000, 1),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else None,
    }

    out = Path("runs") / f"baseline_{args.category}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    with open(out / "test_scores.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "is_defect", "score", "rejected"])
        for (path, label), value, flag in zip(test, test_scores, rejected):
            writer.writerow([path, label, f"{value:.6f}", int(flag)])
    torch.save({"state_dict": model.state_dict(), "threshold": threshold}, out / "model.pt")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()