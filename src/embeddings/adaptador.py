"""Adaptador scikit-learn de los extractores del laboratorio."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.config import D_BUSQUEDA, D_PCA_FISHER_BUSQUEDA
from src.embeddings.base import ExtractorEmbedding
from src.embeddings.fisherfaces import ExtractorFisherfaces
from src.embeddings.lda import ExtractorLDA
from src.embeddings.pca import ExtractorPCA


class TransformadorEmbedding(BaseEstimator, TransformerMixin):
    """Embedding lineal con la API fit/transform de scikit-learn.

    - ``pca``: PCA(d).
    - ``lda``: LDA(min(d, C-1)).
    - ``fisherfaces``: PCA(d_pca_fisher) y después LDA(min(d, C-1)).

    C se calcula en ``fit`` con las etiquetas que ve el fold, de modo que el
    embedding se reaprende por completo en cada partición.
    """

    def __init__(
        self,
        nombre: str = "pca",
        d: int = D_BUSQUEDA,
        d_pca_fisher: int = D_PCA_FISHER_BUSQUEDA,
    ) -> None:
        self.nombre = nombre
        self.d = d
        self.d_pca_fisher = d_pca_fisher

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        extractor = self._crear(y)
        extractor.fit(X, y)
        self.extractor_: ExtractorEmbedding = extractor
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "extractor_")
        return self.extractor_.transform(np.asarray(X, dtype=float))

    def _crear(self, y) -> ExtractorEmbedding:
        if self.nombre == "pca":
            return ExtractorPCA(n_components=self.d)
        if y is None:
            raise ValueError(f"{self.nombre} necesita y: LDA usa las identidades.")
        d_lda = max(1, min(self.d, int(np.unique(y).size) - 1))
        if self.nombre == "lda":
            return ExtractorLDA(n_components=d_lda)
        if self.nombre == "fisherfaces":
            return ExtractorFisherfaces(d_pca=self.d_pca_fisher, d_lda=d_lda)
        raise ValueError(f"Embedding desconocido: {self.nombre}")

    @property
    def dimension(self) -> int:
        """Dimensión del embedding ya ajustado."""
        check_is_fitted(self, "extractor_")
        return self.extractor_.dimension
