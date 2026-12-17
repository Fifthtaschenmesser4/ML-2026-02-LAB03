"""Reconocimiento con los pipelines ganadores de las búsquedas"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.busqueda.ensambles import FabricaEnsambles
from src.busqueda.experimento import RUTA_RESUMEN
from src.config import (
    BUSQUEDAS,
    EMBEDDINGS,
    ENSAMBLES,
    RANDOM_STATE,
    TEST_SIZE,
    asegurar_directorios,
    ruta_modelo_busqueda,
)
from src.datos.division import DivisorEstratificado
from src.interfaz.servicio import CARGADORES
from src.modelos import ConjuntoRostros, Particion, Prediccion


class ModeloNoEntrenado(FileNotFoundError):
    """El pipeline pedido todavía no fue generado por las búsquedas."""


class ServicioEnsambles:
    """Misma partición que ``main.py``; las fotos mostradas son de TEST."""

    def __init__(self, dataset: str = "olivetti") -> None:
        asegurar_directorios()
        if dataset not in CARGADORES:
            raise ValueError(f"Base desconocida: {dataset}")
        self.dataset = dataset
        self.conjunto: ConjuntoRostros = CARGADORES[dataset]().cargar()
        self.particion: Particion = DivisorEstratificado().dividir(self.conjunto)
        self.fabrica = FabricaEnsambles()
        self._memoria: dict[tuple, dict] = {}

    # ------------------------------------------------------------ catálogo
    def disponibles(self) -> list[tuple[str, str, str]]:
        """Combinaciones (embedding, ensamble, búsqueda) con pipeline guardado."""
        return [
            (e, a, b)
            for e in EMBEDDINGS
            for a in ENSAMBLES
            for b in BUSQUEDAS
            if ruta_modelo_busqueda(self.dataset, e, a, b).exists()
        ]

    def etiquetas_prueba(self) -> list[str]:
        return [
            f"Prueba {i} · {self._nombre(int(identidad))}"
            for i, identidad in enumerate(self.particion.y_test)
        ]

    def imagen_prueba(self, indice: int) -> np.ndarray:
        self._exigir_indice(indice)
        return self.particion.images_test[indice]

    def metricas(self, embedding: str, ensamble: str, busqueda: str) -> dict | None:
        """Fila del resumen de búsquedas (CV, TEST y tiempos) si existe."""
        if not RUTA_RESUMEN.exists():
            return None
        tabla = pd.read_csv(RUTA_RESUMEN)
        fila = tabla[
            (tabla["dataset"] == self.dataset)
            & (tabla["embedding"] == embedding)
            & (tabla["algoritmo"] == ensamble)
            & (tabla["busqueda"] == busqueda)
        ]
        return None if fila.empty else fila.iloc[0].to_dict()

    def mejores_parametros(self, embedding: str, ensamble: str, busqueda: str) -> dict:
        return dict(self._obtener_bundle(embedding, ensamble, busqueda)["mejores_parametros"])

    # ----------------------------------------------------------- predicción
    def predecir(self, indice: int, embedding: str, ensamble: str, busqueda: str) -> Prediccion:
        self._exigir_indice(indice)
        bundle = self._obtener_bundle(embedding, ensamble, busqueda)
        pipeline = bundle["pipeline"]
        x = self.particion.X_test[indice : indice + 1]
        probabilidad = np.asarray(pipeline.predict_proba(x)[0], dtype=float)
        clases = np.asarray(pipeline.classes_)
        orden = np.argsort(probabilidad)[::-1]
        ganador = int(orden[0])
        predicha = int(clases[ganador])
        real = int(self.particion.y_test[indice])
        todas = [(self._nombre(int(clases[i])), float(probabilidad[i])) for i in orden]
        return Prediccion(
            indice=indice,
            identidad_real=real,
            identidad_predicha=predicha,
            nombre_real=self._nombre(real),
            nombre_predicho=self._nombre(predicha),
            probabilidad=float(probabilidad[ganador]),
            acierto=predicha == real,
            top=todas[:10],
            nota_probabilidad=self.fabrica.nota_probabilidad(ensamble),
            probabilidades=todas,
        )

    # -------------------------------------------------------------- internos
    def _obtener_bundle(self, embedding: str, ensamble: str, busqueda: str) -> dict:
        clave = (embedding, ensamble, busqueda, RANDOM_STATE, TEST_SIZE)
        if clave in self._memoria:
            return self._memoria[clave]
        ruta = ruta_modelo_busqueda(self.dataset, embedding, ensamble, busqueda)
        if not ruta.exists():
            raise ModeloNoEntrenado(
                f"Falta {ruta.name}. Genérelo con:\n"
                f"python main.py busqueda-{self.dataset} --embedding {embedding} "
                f"--ensamble {ensamble} --busqueda {busqueda}"
            )
        bundle = joblib.load(ruta)
        if bundle.get("random_state") != RANDOM_STATE or bundle.get("test_size") != TEST_SIZE:
            raise ModeloNoEntrenado(
                f"{ruta.name} se entrenó con otra semilla o tamaño de TEST; vuelva a ejecutarlo."
            )
        if not np.array_equal(bundle.get("indices_test"), self.particion.indices_test):
            raise ModeloNoEntrenado(
                f"{ruta.name} usa otra partición TRAIN/TEST; vuelva a ejecutar la búsqueda."
            )
        self._memoria[clave] = bundle
        return bundle

    def _nombre(self, identidad: int) -> str:
        nombres = self.conjunto.nombres_identidades
        if 0 <= identidad < len(nombres):
            return str(nombres[identidad])
        return f"Identidad {identidad}"

    def _exigir_indice(self, indice: int) -> None:
        n = self.particion.images_test.shape[0]
        if indice < 0 or indice >= n:
            raise IndexError(f"La prueba {indice} no existe. Hay {n} fotografías de test.")


def formatear_parametros(parametros: dict) -> str:
    """``clasificador__n_estimators`` → ``n_estimators`` para mostrar."""
    limpio = {k.replace("clasificador__", ""): v for k, v in parametros.items()}
    return json.dumps(limpio, ensure_ascii=False, default=str)
