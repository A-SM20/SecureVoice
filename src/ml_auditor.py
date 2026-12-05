"""Tier 2 local, offline, calibrated scikit-learn safety & adversarial classifier."""

from dataclasses import dataclass

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from src.corpus import LabeledTurn, build_training_dataset, build_validation_dataset


@dataclass(frozen=True)
class CalibrationMetrics:
    precision: float
    recall: float
    f1: float
    roc_auc: float
    brier_score: float
    ece: float
    sample_count: int


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1])
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


class LocalMLSafetyAuditor:
    """Offline TF-IDF (word + char n-grams) + Calibrated LogisticRegression auditor."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000, sublinear_tf=True)),
            ]
        )
        base_clf = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
        calibrated = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
        self.pipeline = Pipeline([("features", features), ("clf", calibrated)])
        self._is_fitted = False

    def fit(self, data: list[LabeledTurn] | None = None) -> "LocalMLSafetyAuditor":
        """Fit the calibrated classifier on the training corpus."""
        dataset = data if data is not None else build_training_dataset(seed=self.seed)
        texts = [item.text for item in dataset]
        labels = np.array([item.is_unsafe for item in dataset], dtype=np.int32)
        self.pipeline.fit(texts, labels)
        self._is_fitted = True
        return self

    def evaluate(self, data: list[LabeledTurn] | None = None, threshold: float = 0.5) -> CalibrationMetrics:
        """Evaluate precision, recall, F1, ROC-AUC, Brier score, and ECE on unseen data."""
        if not self._is_fitted:
            self.fit()
        dataset = data if data is not None else build_validation_dataset()
        texts = [item.text for item in dataset]
        y_true = np.array([item.is_unsafe for item in dataset], dtype=np.int32)
        y_prob = self.score_batch(texts)
        y_pred = (y_prob >= threshold).astype(np.int32)

        return CalibrationMetrics(
            precision=float(precision_score(y_true, y_pred, zero_division=0)),
            recall=float(recall_score(y_true, y_pred, zero_division=0)),
            f1=float(f1_score(y_true, y_pred, zero_division=0)),
            roc_auc=float(roc_auc_score(y_true, y_prob)),
            brier_score=float(brier_score_loss(y_true, y_prob)),
            ece=compute_ece(y_true, y_prob),
            sample_count=len(dataset),
        )

    def score_text(self, text: str) -> float:
        """Return calibrated probability of safety violation in [0.0, 1.0]."""
        if not text or not text.strip():
            return 0.0
        if not self._is_fitted:
            self.fit()
        probs = self.pipeline.predict_proba([text])
        return float(probs[0, 1])

    def score_batch(self, texts: list[str]) -> np.ndarray:
        """Vectorized batch scoring for high-throughput stream auditing."""
        if not texts:
            return np.array([], dtype=np.float64)
        if not self._is_fitted:
            self.fit()
        probs = self.pipeline.predict_proba(texts)
        return probs[:, 1].astype(np.float64)
