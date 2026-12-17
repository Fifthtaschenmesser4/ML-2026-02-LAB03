"""Las 18 búsquedas por base: 3 embeddings × 3 ensambles × {Grid, Random}.


Se usa el 75% de los datos para TRAIN. Los folds son los mismos para los 
18 experimentos.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.busqueda.ensambles import FabricaEnsambles
from src.config import (
    BUSQUEDAS,
    CV_FOLDS,
    DIR_BUSQUEDAS,
    DIR_RESULTADOS,
    EMBEDDINGS,
    N_ITER_RANDOM,
    RANDOM_STATE,
    TEST_SIZE,
    asegurar_directorios,
    ruta_modelo_busqueda,
)
from src.embeddings.fabrica import FabricaExtractores
from src.evaluacion.visualizacion import Visualizador
from src.modelos import ConjuntoRostros, Particion

RUTA_RESUMEN = DIR_RESULTADOS / "resumen_busquedas.csv"
RUTA_ERRORES = DIR_RESULTADOS / "errores_por_identidad.csv"
RUTA_ENTORNO = DIR_RESULTADOS / "entorno.json"
CLAVE = ["dataset", "embedding", "algoritmo", "busqueda"]


@dataclass(frozen=True)
class FiltroBusqueda:
    """Permite correr solo una parte de la matriz (por ejemplo, para depurar)."""

    embeddings: tuple[str, ...] = EMBEDDINGS
    ensambles: tuple[str, ...] = ("rf", "ada", "gb")
    busquedas: tuple[str, ...] = BUSQUEDAS

    @property
    def es_completo(self) -> bool:
        return (
            set(self.embeddings) == set(EMBEDDINGS)
            and set(self.ensambles) == {"rf", "ada", "gb"}
            and set(self.busquedas) == set(BUSQUEDAS)
        )


class ExperimentoBusqueda:
    """Ejecuta, evalúa y guarda la evidencia de las búsquedas de una base."""

    def __init__(
        self,
        fabrica_extractores: FabricaExtractores | None = None,
        fabrica_ensambles: FabricaEnsambles | None = None,
        visualizador: Visualizador | None = None,
        n_folds: int = CV_FOLDS,
        n_iter: int = N_ITER_RANDOM,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.fabrica_extractores = fabrica_extractores or FabricaExtractores()
        self.fabrica_ensambles = fabrica_ensambles or FabricaEnsambles()
        self.visualizador = visualizador or Visualizador()
        self.n_folds = n_folds
        self.n_iter = n_iter
        self.random_state = random_state

    # ---------------------------- API
    def ejecutar(
        self,
        conjunto: ConjuntoRostros,
        particion: Particion,
        filtro: FiltroBusqueda | None = None,
    ) -> pd.DataFrame:
        asegurar_directorios()
        filtro = filtro or FiltroBusqueda()
        dataset = conjunto.nombre
        carpeta = DIR_BUSQUEDAS / dataset
        carpeta.mkdir(parents=True, exist_ok=True)

        folds = self._folds(particion)
        self._guardar_indices(dataset, particion, folds)
        self._guardar_entorno()

        representaciones = self.fabrica_extractores.para_busqueda()
        comun = dict(
            cv=folds,
            scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
            refit="f1_macro",
            n_jobs=1,
            return_train_score=True,
            error_score="raise",
        )

        # parte 1
        realizadas: list[tuple[str, str, str, object, float]] = []
        total = (
            len(filtro.embeddings) * len(filtro.ensambles) * len(filtro.busquedas)
        )
        numero = 0
        for rep in filtro.embeddings:
            for alg in filtro.ensambles:
                pipe = Pipeline(
                    [
                        ("embedding", clone(representaciones[rep])),
                        ("clasificador", self.fabrica_ensambles.crear(alg)),
                    ]
                )
                espacio = self.fabrica_ensambles.espacio(alg)
                for nombre in filtro.busquedas:
                    numero += 1
                    busqueda = self._crear_busqueda(nombre, pipe, espacio, comun)
                    inicio = perf_counter()
                    busqueda.fit(particion.X_train, particion.y_train)
                    segundos = perf_counter() - inicio
                    realizadas.append((rep, alg, nombre, busqueda, segundos))
                    pd.DataFrame(busqueda.cv_results_).to_csv(
                        carpeta / f"{rep}_{alg}_{nombre.lower()}_cv.csv", index=False
                    )
                    joblib.dump(
                        self._bundle(conjunto, rep, alg, nombre, busqueda, particion),
                        ruta_modelo_busqueda(dataset, rep, alg, nombre),
                    )
                    print(
                        f"  [{numero:>2}/{total}] {dataset:8} {rep:12} {alg:4} {nombre:6} "
                        f"CV macro-F1={busqueda.best_score_:.3f}  {segundos:7.1f}s"
                    )

        # parte 2, acá se hacen las predicciones usando TEST.
        filas, errores = [], []
        for rep, alg, nombre, busqueda, segundos in realizadas:
            fila, error = self._evaluar_test(
                conjunto, particion, rep, alg, nombre, busqueda, segundos, carpeta
            )
            filas.append(fila)
            errores.append(error)
            print(
                f"  TEST {rep:12} {alg:4} {nombre:6} "
                f"macro-F1={fila['f1_test']:.3f}  acc={fila['accuracy_test']:.3f}"
            )

        resumen = self._guardar_tabla(pd.DataFrame(filas), RUTA_RESUMEN)
        self._guardar_tabla(pd.concat(errores, ignore_index=True), RUTA_ERRORES)
        return resumen[resumen["dataset"] == dataset].reset_index(drop=True)

    # ------------------------------------------------------------ internos
    def _folds(self, particion: Particion) -> list[tuple[np.ndarray, np.ndarray]]:
        divisor = StratifiedKFold(
            self.n_folds, shuffle=True, random_state=self.random_state
        )
        return list(divisor.split(particion.X_train, particion.y_train))

    def _crear_busqueda(self, nombre: str, pipe: Pipeline, espacio: dict, comun: dict):
        if nombre == "Grid":
            return GridSearchCV(clone(pipe), espacio, **comun)
        if nombre == "Random":
            return RandomizedSearchCV(
                clone(pipe),
                espacio,
                n_iter=self.n_iter,
                random_state=self.random_state,
                **comun,
            )
        raise ValueError(f"Estrategia de búsqueda desconocida: {nombre}")

    def _evaluar_test(
        self,
        conjunto: ConjuntoRostros,
        particion: Particion,
        rep: str,
        alg: str,
        nombre: str,
        busqueda,
        segundos: float,
        carpeta: Path,
    ) -> tuple[dict, pd.DataFrame]:
        dataset = conjunto.nombre
        inicio = perf_counter()
        pred = busqueda.predict(particion.X_test)
        t_pred = perf_counter() - inicio
        y_test = particion.y_test
        etiquetas = np.unique(particion.y_train)
        matriz = confusion_matrix(y_test, pred, labels=etiquetas)
        pd.DataFrame(matriz).to_csv(
            carpeta / f"{rep}_{alg}_{nombre.lower()}_confusion.csv", index=False
        )
        self.visualizador.confusion_ensamble(matriz, dataset, rep, alg, nombre)

        mejor = busqueda.best_index_
        res = busqueda.cv_results_
        fila = dict(
            dataset=dataset,
            embedding=rep,
            algoritmo=alg,
            busqueda=nombre,
            n_clases=conjunto.n_clases,
            n_candidatos=len(res["params"]),
            mejores_parametros=json.dumps(busqueda.best_params_, default=str),
            f1_cv=float(busqueda.best_score_),
            de_cv=float(res["std_test_f1_macro"][mejor]),
            accuracy_cv=float(res["mean_test_accuracy"][mejor]),
            f1_train=float(res["mean_train_f1_macro"][mejor]),
            tiempo_busqueda_s=float(segundos),
            tiempo_refit_s=float(busqueda.refit_time_),
            tiempo_prediccion_s=float(t_pred),
            accuracy_test=float(accuracy_score(y_test, pred)),
            f1_test=float(f1_score(y_test, pred, average="macro", zero_division=0)),
        )

        aciertos = np.diag(matriz)
        n_test = matriz.sum(axis=1)
        nombres = conjunto.nombres_identidades
        error = pd.DataFrame(
            {
                "dataset": dataset,
                "embedding": rep,
                "algoritmo": alg,
                "busqueda": nombre,
                "identidad": [
                    str(nombres[int(c)]) if int(c) < len(nombres) else str(int(c))
                    for c in etiquetas
                ],
                "n_test": n_test,
                "aciertos": aciertos,
                "errores": n_test - aciertos,
                "recall": np.divide(
                    aciertos, n_test, out=np.zeros(len(n_test)), where=n_test > 0
                ),
            }
        )
        return fila, error

    def _bundle(self, conjunto, rep, alg, nombre, busqueda, particion) -> dict:
        return {
            "pipeline": busqueda.best_estimator_,
            "dataset": conjunto.nombre,
            "embedding": rep,
            "algoritmo": alg,
            "busqueda": nombre,
            "mejores_parametros": busqueda.best_params_,
            "f1_cv": float(busqueda.best_score_),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "n_clases": conjunto.n_clases,
            "nombres": [str(n) for n in conjunto.nombres_identidades],
            "alto": conjunto.alto,
            "ancho": conjunto.ancho,
            "indices_test": particion.indices_test,
        }

    @staticmethod
    def _guardar_tabla(nuevo: pd.DataFrame, ruta: Path) -> pd.DataFrame:
        """Reemplaza solo las filas de las mismas combinaciones; conserva el resto."""
        if ruta.exists():
            previo = pd.read_csv(ruta)
            claves_nuevas = set(map(tuple, nuevo[CLAVE].astype(str).values))
            mascara = [
                tuple(fila) not in claves_nuevas
                for fila in previo[CLAVE].astype(str).values
            ]
            nuevo = pd.concat([previo[mascara], nuevo], ignore_index=True)
        orden = {"pca": 0, "lda": 1, "fisherfaces": 2}
        nuevo = (
            nuevo.assign(_o=nuevo["embedding"].map(orden))
            .sort_values(["dataset", "_o", "algoritmo", "busqueda"])
            .drop(columns="_o")
            .reset_index(drop=True)
        )
        redondeo = {
            c: 6
            for c in nuevo.columns
            if c.startswith(("f1_", "accuracy_", "de_", "recall"))
        }
        redondeo.update({c: 4 for c in nuevo.columns if c.startswith("tiempo_")})
        nuevo.round(redondeo).to_csv(ruta, index=False)
        print(f"Tabla guardada en {ruta}")
        return nuevo

    def _guardar_indices(self, dataset: str, particion: Particion, folds) -> None:
        """Índices del split y de los folds, para reproducir la evidencia."""
        datos = {
            "indices_train": particion.indices_train,
            "indices_test": particion.indices_test,
        }
        for i, (tr, va) in enumerate(folds, start=1):
            datos[f"fold{i}_subtrain"] = tr
            datos[f"fold{i}_validacion"] = va
        np.savez(DIR_BUSQUEDAS / f"{dataset}_indices.npz", **datos)

    @staticmethod
    def _guardar_entorno() -> None:
        import sklearn

        info = {
            "python": sys.version.split()[0],
            "plataforma": platform.platform(),
            "procesador": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        }
        RUTA_ENTORNO.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
