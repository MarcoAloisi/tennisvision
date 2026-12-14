"""Court keypoint model: ResNet50 regressing the 14 keypoints at 224 x 224.

The recipe of 2024 (app/training/tcourt_training.ipynb at tag v1.0-2024), with its bug
fixed, the best epoch kept, a cosine learning rate and a fixed seed. The Colab notebook
(training/colab/train.ipynb) clones the repo and calls train(); it needs a CUDA GPU.
"""

import hashlib
import json
import os
import platform
import subprocess
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

DATA_ID = "1lhAaeQCmk2y440PmagA0KmIVBIysVMwu"  # TennisCourtDetector: 8841 images, 14 keypoints
SIZE = 224
KEYPOINTS = 14


@dataclass(frozen=True)
class Recipe:
    epochs: int = 50
    batch: int = 32
    lr: float = 1e-4
    eta_min: float = 1e-6  # cosine decay to 1 % of the start
    seed: int = 0  # same data order and initial head on every run
    weights: str = "IMAGENET1K_V1"  # what pretrained=True loaded in 2024


def dataset(root: Path) -> Path:
    """Download and unpack the data once; returns the folder with data_train.json."""
    if not root.exists():
        import gdown  # ty: ignore[import-not-found]  # Colab only

        archive = Path(gdown.download(id=DATA_ID, output="/content/", quiet=False))
        # The archive has no published checksum: record it, so a later run can tell
        # whether it trained on the same bytes.
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        # Third-party archive: never let a member path escape root (zip-slip / tar-slip).
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as z:
                z.extractall(root)  # zipfile drops absolute paths and ".." itself
        else:
            with tarfile.open(archive) as t:
                t.extractall(root, filter="data")  # rejects escaping paths and links
        (root / "ARCHIVE_SHA256").write_text(digest)
    return next(root.rglob("data_train.json")).parent


class CourtKeypoints(Dataset):
    def __init__(self, data_dir: Path, split: str, limit: int | None = None):
        self.images = data_dir / "images"
        self.items = json.loads((data_dir / f"data_{split}.json").read_text())[:limit]
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((SIZE, SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, np.ndarray]:
        item = self.items[index]
        image = cv2.imread(str(self.images / f"{item['id']}.png"))
        if image is None:
            raise FileNotFoundError(self.images / f"{item['id']}.png")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        keypoints = np.array(item["kps"], dtype=np.float32).flatten()
        keypoints[::2] *= SIZE / width
        keypoints[1::2] *= SIZE / height
        return self.transform(image), keypoints


def train(run: Path, data_root: Path, smoke: bool = False) -> list[Path]:
    """Train into run/, resuming from run/checkpoint.pt if a session dropped.

    Keeps the epoch with the lowest validation error (best.pth), not the last one: on
    this data the validation error moves by up to 2x between epochs. Seeded, not
    bit-exact: cuDNN kernels and a resumed data order can differ between runs.
    """
    recipe = Recipe(epochs=1) if smoke else Recipe()
    torch.manual_seed(recipe.seed)
    data_dir = dataset(data_root)
    limit = 256 if smoke else None

    def loader(split: str, shuffle: bool) -> DataLoader:
        return DataLoader(
            CourtKeypoints(data_dir, split, limit),
            batch_size=recipe.batch,
            shuffle=shuffle,
            num_workers=os.cpu_count() or 2,
            pin_memory=True,
            persistent_workers=True,
            generator=torch.Generator().manual_seed(recipe.seed),
        )

    train_data, val_data = loader("train", True), loader("val", False)
    model = models.resnet50(weights=models.ResNet50_Weights[recipe.weights])
    model.fc = torch.nn.Linear(model.fc.in_features, KEYPOINTS * 2)
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe.lr)
    # Large steps early, small ones at the end so the weights settle instead of
    # wandering (court_v1, at a constant 1e-4, never settled). Created before
    # optimizer.load_state_dict, as the PyTorch docs require on resume.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=recipe.epochs, eta_min=recipe.eta_min
    )
    mse = torch.nn.MSELoss()

    run.mkdir(parents=True, exist_ok=True)
    checkpoint, log = run / "checkpoint.pt", run / "results.csv"
    best_weights, last_weights = run / "best.pth", run / "last.pth"
    config_file = run / "config.json"
    config_file.write_text(json.dumps(_provenance(recipe, data_root), indent=2))
    start, best_px = 0, float("inf")
    if checkpoint.exists():  # Colab dropped mid-run: continue from Drive
        state = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start, best_px = state["epoch"] + 1, state["best_px"]
    else:
        log.write_text("epoch,lr,train_mse,val_mse,val_px_224,seconds\n")

    for epoch in range(start, recipe.epochs):
        began = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        train_mse = 0.0
        for images, keypoints in train_data:
            images = images.cuda(non_blocking=True)
            keypoints = keypoints.cuda(non_blocking=True)
            optimizer.zero_grad()
            loss = mse(model(images), keypoints)
            loss.backward()
            optimizer.step()
            train_mse += loss.item() * len(images)
        scheduler.step()  # once per epoch, after the optimizer steps
        model.eval()
        val_mse = val_px = 0.0
        with torch.no_grad():
            for images, keypoints in val_data:
                images = images.cuda(non_blocking=True)
                keypoints = keypoints.cuda(non_blocking=True)
                predicted = model(images)
                val_mse += mse(predicted, keypoints).item() * len(images)
                error = (predicted - keypoints).view(-1, KEYPOINTS, 2).norm(dim=2)
                val_px += error.mean(dim=1).sum().item()
        n_train, n_val = len(train_data.dataset), len(val_data.dataset)  # ty: ignore[invalid-argument-type]
        val_px /= n_val
        if val_px < best_px:
            best_px = val_px
            # A plain state_dict: the format detection.load_court_model reads.
            torch.save(model.state_dict(), best_weights)
        row = (epoch, lr, train_mse / n_train, val_mse / n_val, val_px)
        seconds = time.perf_counter() - began
        with log.open("a") as f:
            f.write("{},{:.2e},{:.3f},{:.3f},{:.2f},{:.1f}\n".format(*row, seconds))
        print(
            "epoch {} | lr {:.1e} | train mse {:.3f} | val mse {:.3f} | val error "
            "{:.2f} px (224) | best {:.2f} | {:.0f} s".format(*row, best_px, seconds)
        )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_px": best_px,
            },
            checkpoint,
        )

    torch.save(model.state_dict(), last_weights)
    return [best_weights, last_weights, log, config_file]


def _provenance(recipe: Recipe, data_root: Path) -> dict:
    """The recipe plus what it ran on, saved next to the weights."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    sha_file = data_root / "ARCHIVE_SHA256"
    return {
        **asdict(recipe),
        "data": f"gdrive:{DATA_ID}",
        "data_sha256": sha_file.read_text() if sha_file.exists() else None,
        "commit": commit or None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
    }
