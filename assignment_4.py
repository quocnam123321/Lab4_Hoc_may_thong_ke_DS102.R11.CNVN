from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from main import LABEL, PROJECT_DIR, SVM_PARAMS, get_data
from SVM import SVM


BATCH_SIZE = 64


def fit_sklearn(X, y, scale, epochs, *, verbose=False):
    model = SGDClassifier(
        loss="hinge", alpha=0.01, learning_rate="constant", eta0=0.05,
        shuffle=False, random_state=42,
    )
    classes = list(LABEL.values())
    rng = np.random.default_rng(42)

    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            X_batch = X[indices].astype(np.float32)
            X_batch *= scale
            model.partial_fit(X_batch, y[indices], classes=classes)
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} complete", flush=True)

    return model


def evaluate_sklearn(model, X, y_true, scale):
    y_predict = np.empty_like(y_true)
    for start in range(0, len(X), BATCH_SIZE):
        stop = start + BATCH_SIZE
        X_batch = X[start:stop].astype(np.float32)
        X_batch *= scale
        y_predict[start:stop] = model.predict(X_batch)

    positive = LABEL["PNEUMONIA"]
    precision = precision_score(y_true, y_predict, pos_label=positive, zero_division=0)
    recall = recall_score(y_true, y_predict, pos_label=positive, zero_division=0)
    f1 = f1_score(y_true, y_predict, pos_label=positive, zero_division=0)
    return precision, recall, f1


if __name__ == "__main__":
    print("Preparing training images at 512 x 512...", flush=True)
    with TemporaryDirectory(prefix=".bai4-pixels-", dir=PROJECT_DIR) as temp_dir:
        X_train, y_train = get_data("train", storage_path=Path(temp_dir) / "train.npy")
        print(f"Training NumPy SVM on {len(y_train):,} images", flush=True)
        numpy_model = SVM(**SVM_PARAMS)
        numpy_model.fit(X_train, y_train, verbose=True)

        print(f"Training scikit-learn SVM on {len(y_train):,} images", flush=True)
        scale = numpy_model.input_scale
        sklearn_model = fit_sklearn(X_train, y_train, scale, numpy_model.epochs, verbose=True)
        del X_train, y_train

    X_test, y_test = get_data("test")
    print(f"Evaluating both models on {len(y_test):,} test images", flush=True)
    scores = numpy_model.evaluate(X_test, y_test, positive_label=LABEL["PNEUMONIA"])
    precision, recall, f1 = evaluate_sklearn(sklearn_model, X_test, y_test, scale)

    print(f"Precision: NumPy {scores['precision']:.4f} | sklearn {precision:.4f}")
    print(f"Recall:    NumPy {scores['recall']:.4f} | sklearn {recall:.4f}")
    print(f"F1:        NumPy {scores['f1']:.4f} | sklearn {f1:.4f}")
