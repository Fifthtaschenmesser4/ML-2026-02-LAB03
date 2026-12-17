"""Random Forest, AdaBoost y Gradient Boosting con espacios de búsqueda fijos.

Los mismos modelos y espacios se usan en Grid y en Random
con 12 combinaciones cada uno.
"""

from __future__ import annotations

from sklearn.base import ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import ENSAMBLES, RANDOM_STATE

PREFIJO = "clasificador__"


class FabricaEnsambles:
    """Entrega un ensamble nuevo (sin ajustar) y su espacio de búsqueda."""

    def disponibles(self) -> tuple[str, ...]:
        return ENSAMBLES

    def crear(self, nombre: str) -> ClassifierMixin:
        if nombre == "rf":
            return RandomForestClassifier(
                bootstrap=True,
                max_features="sqrt",
                n_jobs=1,
                random_state=RANDOM_STATE,
            )
        if nombre == "ada":
            return AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                random_state=RANDOM_STATE,
            )
        if nombre == "gb":
            return GradientBoostingClassifier(
                loss="log_loss",
                subsample=1.0,
                random_state=RANDOM_STATE,
            )
        raise ValueError(f"Ensamble desconocido: {nombre}")

    def espacio(self, nombre: str) -> dict[str, list]:
        """12 combinaciones por ensamble"""
        p = PREFIJO
        espacios = {
            "rf": {
                p + "n_estimators": [100, 200],
                p + "max_depth": [10, 20, None],
                p + "min_samples_leaf": [1, 2],
            },
            "ada": {
                p + "n_estimators": [100, 200],
                p + "learning_rate": [0.05, 0.1, 1.0],
                p + "estimator__max_depth": [1, 2],
            },
            "gb": {
                p + "n_estimators": [50, 100],
                p + "learning_rate": [0.05, 0.1],
                p + "max_depth": [1, 2, 3],
            },
        }
        if nombre not in espacios:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return espacios[nombre]

    def n_candidatos(self, nombre: str) -> int:
        total = 1
        for valores in self.espacio(nombre).values():
            total *= len(valores)
        return total

    def etiqueta(self, nombre: str) -> str:
        etiquetas = {"rf": "Random Forest", "ada": "AdaBoost", "gb": "Gradient Boosting"}
        if nombre not in etiquetas:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return etiquetas[nombre]

    def nota_probabilidad(self, nombre: str) -> str:
        """Qué significa el número que muestra la interfaz."""
        notas = {
            "rf": (
                "Random Forest: promedio de las probabilidades que entrega cada árbol "
                "(proporción de la identidad en su hoja)."
            ),
            "ada": (
                "AdaBoost (SAMME): los árboles votan con un peso. El número es el "
                "voto ponderado normalizado; no es una probabilidad calibrada."
            ),
            "gb": (
                "Gradient Boosting: una puntuación por identidad (suma de "
                "correcciones) convertida a probabilidades con softmax."
            ),
        }
        if nombre not in notas:
            raise ValueError(f"Ensamble desconocido: {nombre}")
        return notas[nombre]
