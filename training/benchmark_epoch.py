# /// script
# requires-python = ">=3.11"
# dependencies = ["ultralytics==8.4.235", "roboflow", "torch", "torchvision"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu130" }
# torchvision = { index = "pytorch-cu130" }
#
# [[tool.uv.index]]
# name = "pytorch-cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
# ///
"""Time training epochs of the 2024 ball recipe on whatever GPU this runs on.

Same recipe everywhere (YOLO11x, 640 px, batch 8, AMP), so seconds per epoch
compare across machines. Epoch 1 is warm-up (cuDNN autotune, caches) and is
reported but left out of the median.

Local (RTX):  uv run --env-file .env training/benchmark_epoch.py
Colab:        %run benchmark_epoch.py   (ROBOFLOW_API_KEY in Colab Secrets; %run keeps
              the notebook kernel, which Colab Secrets need)
"""

import os
import statistics
import time

import torch
from roboflow import Roboflow
from ultralytics import YOLO

EPOCHS, BATCH, IMGSZ = 4, 8, 640


def api_key() -> str:
    try:  # Colab: read the key from the Secrets panel
        from google.colab import userdata

        return userdata.get("ROBOFLOW_API_KEY")
    except ImportError:
        return os.environ["ROBOFLOW_API_KEY"]


def main() -> None:
    assert torch.cuda.is_available(), "no CUDA GPU: this would time the CPU"
    gpu = torch.cuda.get_device_name(0)
    dataset = (
        Roboflow(api_key=api_key())
        .workspace("viren-dhanwani")
        .project("tennis-ball-detection")
        .version(6)
        .download("yolov11", location="datasets/tennis-ball", overwrite=False)
    )

    marks: list[float] = []
    model = YOLO("yolo11x.pt")
    model.add_callback(
        "on_train_epoch_start", lambda _: marks.append(time.perf_counter())
    )
    model.add_callback(
        "on_train_epoch_end", lambda _: marks.append(time.perf_counter())
    )
    trainer_args = {
        "data": f"{dataset.location}/data.yaml",
        "epochs": EPOCHS,
        "batch": BATCH,
        "imgsz": IMGSZ,
    }
    model.train(
        **trainer_args,
        val=False,
        plots=False,
        project="runs/benchmark",
        name="epoch",
        exist_ok=True,
    )

    epochs = [end - start for start, end in zip(marks[::2], marks[1::2], strict=True)]
    images = len(model.trainer.train_loader.dataset)
    steady = statistics.median(epochs[1:])
    print(
        f"\nGPU: {gpu} | torch {torch.__version__} | {images} train images | batch {BATCH} | {IMGSZ} px"
    )
    print("epoch seconds:", ", ".join(f"{s:.1f}" for s in epochs), "(first is warm-up)")
    print(
        f"median epoch: {steady:.1f} s  ->  {images / steady:.1f} img/s  ->  100 epochs ~ {100 * steady / 60:.0f} min"
    )


if __name__ == "__main__":
    main()
