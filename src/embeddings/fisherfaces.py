"""Fisherfaces: PCA comprime y LDA discrimina."""

from __future__ import annotations

import numpy as np

from src.embeddings.base import ExtractorEmbedding
from src.embeddings.lda import ExtractorLDA
from src.embeddings.pca import ExtractorPCA


class ExtractorFisherfaces(ExtractorEmbedding):
    """Proyección z = W_LDAᵀ W_PCAᵀ (x − μ), ajustada solo con TRAIN.

    Orden:
    1. PCA(d_pca) se ajusta solo con X_train (ahí se estima μ).
    2. LDA(d_lda) se ajusta sobre la salida del PCA de TRAIN, con y_train.
    3. TEST pasa por ambas proyecciones sin reajustar nada.
    """

    nombre = "fisherfaces"

    def __init__(self, d_pca: int, d_lda: int) -> None:
        if d_pca < 1 or d_lda < 1:
            raise ValueError("Fisherfaces requiere d_pca y d_lda positivos.")
        if d_lda > d_pca:
            raise ValueError(
                f"d_lda={d_lda} supera d_pca={d_pca}. "
                "Debe cumplirse d_lda <= min(C-1, d_pca)."
            )
        self.d_pca = int(d_pca)
        self.d_lda = int(d_lda)
        self._pca = ExtractorPCA(n_components=self.d_pca)
        self._lda = ExtractorLDA(n_components=self.d_lda)
        self._ajustado = False

    @property
    def dimension(self) -> int:
        return self.d_lda

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> ExtractorFisherfaces:
        # LDA es supervisado: sin identidades no hay Fisherfaces.
        if y is None:
            raise ValueError("Fisherfaces necesita y_train: LDA usa las identidades.")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X debe tener forma (N, p).")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X e y deben tener el mismo número de filas.")
        if not np.isfinite(X).all():
            raise ValueError("X contiene valores no finitos.")

        n_muestras = X.shape[0]
        n_clases = int(np.unique(y).size)
        maximo_lda = min(n_clases - 1, self.d_pca)
        if self.d_lda > maximo_lda:
            raise ValueError(
                f"d_lda={self.d_lda} supera min(C-1, d_pca)={maximo_lda} "
                f"(C={n_clases}, d_pca={self.d_pca})."
            )
        # Tras centrar, el rango de X es a lo sumo N - 1.
        rango_maximo = min(n_muestras - 1, X.shape[1])
        if self.d_pca > rango_maximo:
            raise ValueError(
                f"d_pca={self.d_pca} supera el rango máximo {rango_maximo} de TRAIN."
            )

        # Paso 1: PCA solo con TRAIN, sin usar y.
        self._pca.fit(X)
        Z_pca = self._pca.transform(X)

        # Paso 2: LDA con las identidades, sobre el espacio PCA de TRAIN.
        self._lda.fit(Z_pca, y)
        self._ajustado = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._ajustado:
            raise RuntimeError("Fisherfaces: llame a fit con TRAIN antes de transform.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X debe tener forma (N, p).")
        if not np.isfinite(X).all():
            raise ValueError("X contiene valores no finitos.")

        # Mismas proyecciones aprendidas en TRAIN; no se reajusta nada.
        Z_pca = self._pca.transform(X)
        Z_lda = self._lda.transform(Z_pca)
        return self.comprobar(Z_lda, X.shape[0])
