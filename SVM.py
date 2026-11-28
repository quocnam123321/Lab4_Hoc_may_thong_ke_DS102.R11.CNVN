import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

class SVM:

    def __init__(self, C: float = 1.0, epochs: int = 100, learning_rates: float = 0.01):
        self.C = C
        self.epochs = epochs
        self.learning_rates = learning_rates
        self.W = None
        self.b = 0.0
        self.input_scale = np.float32(1.0)

    def fit(self, X: np.ndarray, y: np.ndarray, *, verbose: bool = False):
        num_samples, num_features = X.shape
        if num_samples == 0:
            raise ValueError("Training data is empty")
        self.W = np.zeros(num_features, dtype=np.float32)
        self.b = 0.0
        self.input_scale = np.float32(
            4.0 / (255 * np.sqrt(num_features)) if X.dtype == np.uint8 else 1.0
        )
        rng = np.random.default_rng(42)

        for epoch in range(self.epochs):
            lr = self.learning_rates / np.sqrt(epoch + 1)
            for index in rng.permutation(num_samples):
                x_i = X[index].astype(np.float32) * self.input_scale
                label = y[index]
                margin = label * (x_i @ self.W + self.b)
                self.W *= 1.0 - lr
                if margin < 1.0:
                    step = lr * self.C * label
                    self.W += step * x_i
                    self.b += step

            if verbose:
                print(f"Epoch {epoch + 1}/{self.epochs} complete", flush=True)

        return self

    def decision_function(self, X: np.ndarray):
        if self.W is None:
            raise ValueError("Fit the SVM before scoring samples")

        weights = self.W * self.input_scale
        if X.ndim == 1:
            return X @ weights + self.b

        scores = np.empty(len(X), dtype=np.float32)
        for start in range(0, len(X), 32):
            stop = start + 32
            scores[start:stop] = X[start:stop] @ weights + self.b
        return scores

    def predict(self, X: np.ndarray):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)

    def loss_fn(self, y_true: np.ndarray, scores: np.ndarray):
        """Evaluate the SGD objective using raw decision scores."""
        hinge = np.maximum(0.0, 1.0 - y_true * scores)
        return float(0.5 * (self.W @ self.W) + self.C * hinge.mean())

    def evaluate(self, X: np.ndarray, y_true: np.ndarray, positive_label: int = 1):
        y_predict = self.predict(X)
        return {
            "precision": precision_score(y_true, y_predict, pos_label=positive_label, zero_division=0),
            "recall": recall_score(y_true, y_predict, pos_label=positive_label, zero_division=0),
            "f1": f1_score(y_true, y_predict, pos_label=positive_label, zero_division=0),
        }
