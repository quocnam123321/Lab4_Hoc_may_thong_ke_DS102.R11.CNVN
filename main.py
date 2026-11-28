from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from SVM import SVM


PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR / "archive" / "chest_xray"
IMAGE_SIZE = (512, 512)
SVM_PARAMS = {"C": 100.0, "epochs": 8, "learning_rates": 0.001}
LABEL = {"NORMAL": 1, "PNEUMONIA": -1}


def get_data(split: str = "train", *, storage_path: Path | None = None):
    files = []
    for folder, label in LABEL.items():
        folder_path = BASE_DIR / split / folder
        for path in sorted(folder_path.iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                files.append((path, label))

    shape = (len(files), IMAGE_SIZE[0] * IMAGE_SIZE[1])
    if storage_path is None:
        images = np.empty(shape, dtype=np.uint8)
    else:
        images = np.lib.format.open_memmap(
            storage_path, mode="w+", dtype=np.uint8, shape=shape
        )

    labels = np.empty(len(files), dtype=np.int8)
    for index, (path, label) in enumerate(files):
        # Read the bytes with Python so Unicode paths work on Windows.
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv.imdecode(encoded, cv.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        image = cv.resize(image, IMAGE_SIZE, interpolation=cv.INTER_NEAREST_EXACT)
        images[index] = image.reshape(-1)
        labels[index] = label

    if storage_path is not None:
        images.flush()
    return images, labels


def main():
    print("Preparing training images at 512 x 512...", flush=True)
    with TemporaryDirectory(prefix=".bai3-pixels-", dir=PROJECT_DIR) as temp_dir:
        X_train, y_train = get_data("train", storage_path=Path(temp_dir) / "train.npy")
        model = SVM(**SVM_PARAMS)
        print(f"Training on {len(y_train):,} images", flush=True)
        model.fit(X_train, y_train, verbose=True)
        del X_train, y_train

    X_test, y_test = get_data("test")
    metrics = model.evaluate(X_test, y_test, positive_label=LABEL["PNEUMONIA"])
    print(f"P: {metrics['precision']:.4f}")
    print(f"R: {metrics['recall']:.4f}")
    print(f"F: {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
