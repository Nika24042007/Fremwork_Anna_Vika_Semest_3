
import os
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchmetrics.image.fid import FrechetInceptionDistance



SYNTHETIC_DIR = Path("./synthetic_data/images")

REAL_DIR = Path("./real_data/images")

BATCH_SIZE = 8

DEVICE = "cpu"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

OUTPUT_FILE = Path("./fid_result.txt")


class ImageDataset(Dataset):

    def __init__(self, folder):

        self.folder = Path(folder)

        self.files = sorted([
            p for p in self.folder.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if len(self.files) < 2:
            raise ValueError(
                f"В папке {self.folder} найдено "
                f"меньше двух изображений."
            )

        print(f"Папка: {self.folder}")
        print(f"Найдено изображений: {len(self.files)}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        image_path = self.files[idx]

        try:
            image = Image.open(image_path).convert("RGB")
            image = image.resize((299, 299), Image.Resampling.BILINEAR)

            # Формат: H x W x C
            image = torch.from_numpy(
                __import__("numpy").array(image)
            )

            # Формат: C x H x W
            image = image.permute(2, 0, 1)

            # Значения пикселей: 0–255
            image = image.to(torch.uint8)

            return image

        except Exception as e:
            raise RuntimeError(
                f"Ошибка чтения изображения {image_path}: {e}"
            )


# ============================================================
# 3. СОЗДАНИЕ ЗАГРУЗЧИКОВ
# ============================================================

real_dataset = ImageDataset(REAL_DIR)
synthetic_dataset = ImageDataset(SYNTHETIC_DIR)

real_loader = DataLoader(
    real_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

synthetic_loader = DataLoader(
    synthetic_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


fid = FrechetInceptionDistance(
    feature=2048,
    normalize=False
).to(DEVICE)

fid.set_dtype(torch.float64)

print("\nНачинаем обработку реальных изображений...")

with torch.no_grad():

    for i, batch in enumerate(real_loader):

        batch = batch.to(DEVICE)

        fid.update(
            batch,
            real=True
        )

        print(
            f"Real: обработано "
            f"{min((i + 1) * BATCH_SIZE, len(real_dataset))}"
            f" / {len(real_dataset)}"
        )

print("\nНачинаем обработку синтетических изображений...")

with torch.no_grad():

    for i, batch in enumerate(synthetic_loader):

        batch = batch.to(DEVICE)

        fid.update(
            batch,
            real=False
        )

        print(
            f"Synthetic: обработано "
            f"{min((i + 1) * BATCH_SIZE, len(synthetic_dataset))}"
            f" / {len(synthetic_dataset)}"
        )



print("\nВычисляем FID...")

fid_score = fid.compute().item()

print("\n===================================")
print("         РЕЗУЛЬТАТ FID")
print("===================================")
print(f"FID: {fid_score:.4f}")
print("===================================")


with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    f.write("FID evaluation\n")
    f.write("====================\n")
    f.write(f"Real images: {len(real_dataset)}\n")
    f.write(f"Synthetic images: {len(synthetic_dataset)}\n")
    f.write(f"FID: {fid_score:.4f}\n")

print(f"\nРезультат сохранён: {OUTPUT_FILE.resolve()}")
