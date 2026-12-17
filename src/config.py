"""Rutas y constantes compartidas del laboratorio.

Toda ruta se calcula desde la raíz del repositorio para que el pipeline
funcione igual si se ejecuta `python main.py` desde cualquier cwd.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del repositorio (un nivel sobre src/).
RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")

DATA_DIR = RAIZ / "data"
DIR_RESULTADOS = DATA_DIR / "resultados"
DIR_MODELOS = DATA_DIR / "modelos"
DIR_FIGURAS = RAIZ / "figuras"
DIR_BUSQUEDAS = DATA_DIR/"busqueda"

_cache = os.getenv("SKLEARN_DATA_HOME", "data/cache").strip() or "data/cache"
DIR_CACHE = Path(_cache) if Path(_cache).is_absolute() else RAIZ / _cache

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.25"))

# Dimensiones que se informan en la tabla. LDA queda acotada a C - 1.
DIMENSIONES = (10, 20, 30)
DIMENSION_MAPAS = 20

TSNE_PERPLEXITY = 30
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1

CLASIFICADORES = ("svm", "knn", "arbol")
EMBEDDINGS = ("pca", "lda", "fisherfaces")


def ruta_modelo(dataset: str, embedding: str, modelo: str, d: int) -> Path:
    """Artefacto joblib de una combinación ya ajustada en TRAIN."""
    return DIR_MODELOS / f"{dataset}_{embedding}_{modelo}_d{d}.joblib"


def asegurar_directorios() -> None:
    """Crea caché, modelos, resultados y figuras si todavía no existen."""
    for ruta in (DIR_CACHE, DIR_MODELOS, DIR_RESULTADOS, DIR_FIGURAS):
        ruta.mkdir(parents=True, exist_ok=True)

D_BUSQUEDA = 20
D_PCA_FISHER_BUSQUEDA = 100
CV_FOLDS = 3
N_ITER_RANDOM = 6

ENSAMBLES = ("rf", "ada", "gb")
BUSQUEDAS = ("Grid", "Random")


def ruta_modelo_busqueda(dataset: str, embedding: str, ensamble: str, busqueda: str) -> Path:
    """Mejor pipeline (embedding + ensamble) de una búsqueda, reajustado con TRAIN."""
    return DIR_MODELOS / f"busqueda_{dataset}_{embedding}_{ensamble}_{busqueda.lower()}.joblib"