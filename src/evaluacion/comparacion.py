"""Comparación de ensambles y de estrategias de búsqueda."""

from __future__ import annotations

import pandas as pd

CLAVE = ["dataset", "embedding", "algoritmo"]


class Comparador:
    """Tablas derivadas del resumen de búsquedas."""

    def grid_vs_random(self, resumen: pd.DataFrame) -> pd.DataFrame:
        """Una fila por dataset × embedding × algoritmo con ambas estrategias."""
        grid = resumen[resumen["busqueda"] == "Grid"].set_index(CLAVE)
        azar = resumen[resumen["busqueda"] == "Random"].set_index(CLAVE)
        comunes = grid.index.intersection(azar.index)
        if len(comunes) == 0:
            return pd.DataFrame()
        g, r = grid.loc[comunes], azar.loc[comunes]
        tabla = pd.DataFrame(
            {
                "f1_cv_grid": g["f1_cv"],
                "f1_cv_random": r["f1_cv"],
                "ganancia_f1_cv": g["f1_cv"] - r["f1_cv"],
                "f1_test_grid": g["f1_test"],
                "f1_test_random": r["f1_test"],
                "tiempo_grid_s": g["tiempo_busqueda_s"],
                "tiempo_random_s": r["tiempo_busqueda_s"],
                "ahorro_s": g["tiempo_busqueda_s"] - r["tiempo_busqueda_s"],
                "ahorro_pct": 100
                * (1 - r["tiempo_busqueda_s"] / g["tiempo_busqueda_s"]),
                # Random muestrea del mismo espacio y con los mismos folds:
                # Grid debe igualar o superar su mejor puntaje de CV.
                "grid_igual_o_mejor_cv": g["f1_cv"] >= r["f1_cv"] - 1e-12,
            }
        )
        return tabla.reset_index()

    def mejor_ensamble(self, resumen: pd.DataFrame) -> pd.DataFrame:
        """Ensamble con mayor macro-F1 de CV por dataset × embedding × búsqueda."""
        if resumen.empty:
            return pd.DataFrame()
        idx = resumen.groupby(["dataset", "embedding", "busqueda"])["f1_cv"].idxmax()
        columnas = [
            "dataset",
            "embedding",
            "busqueda",
            "algoritmo",
            "f1_cv",
            "de_cv",
            "f1_test",
            "accuracy_test",
            "tiempo_busqueda_s",
        ]
        return resumen.loc[idx, columnas].reset_index(drop=True)

    def resumen_por_dataset(self, comparacion: pd.DataFrame) -> pd.DataFrame:
        """Promedios que alimentan la recomendación bajo el presupuesto dado."""
        if comparacion.empty:
            return pd.DataFrame()
        return (
            comparacion.groupby("dataset")
            .agg(
                ganancia_f1_cv_media=("ganancia_f1_cv", "mean"),
                ganancia_f1_cv_max=("ganancia_f1_cv", "max"),
                dif_f1_test_media=(
                    "f1_test_grid",
                    lambda s: (s - comparacion.loc[s.index, "f1_test_random"]).mean(),
                ),
                tiempo_grid_total_s=("tiempo_grid_s", "sum"),
                tiempo_random_total_s=("tiempo_random_s", "sum"),
                ahorro_pct_medio=("ahorro_pct", "mean"),
                grid_nunca_peor_cv=("grid_igual_o_mejor_cv", "all"),
            )
            .reset_index()
        )
