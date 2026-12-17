#!/usr/bin/env python3
"""Interfaz web para revisar rostros de prueba con un modelo ya ajustado.

Uso (con el entorno conda activado):

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

from src.config import BUSQUEDAS, DIMENSIONES, EMBEDDINGS, ENSAMBLES
from src.interfaz.servicio import ServicioReconocimiento
from src.interfaz.servicio_ensambles import (
    ModeloNoEntrenado,
    ServicioEnsambles,
    formatear_parametros,
)
from src.modelos import Prediccion

st.set_page_config(page_title="Embeddings faciales", layout="wide")

BASES = {"olivetti": "Olivetti (40 identidades)", "lfw": "LFW (hasta 50 identidades)"}
MODO_LAB03 = "Ensambles con búsqueda (LAB03)"
MODO_LAB02 = "Clasificadores simples (LAB02)"


@st.cache_resource
def obtener_servicio_lab02(dataset: str) -> ServicioReconocimiento:
    return ServicioReconocimiento(dataset)


@st.cache_resource
def obtener_servicio_lab03(dataset: str) -> ServicioEnsambles:
    return ServicioEnsambles(dataset)


def main() -> None:
    st.title("Reconocimiento de rostros con embeddings lineales")

    with st.sidebar:
        st.header("Modelo")
        dataset = st.radio("Base de datos", options=list(BASES), format_func=BASES.get)
        modo = st.radio("Experimento", options=[MODO_LAB03, MODO_LAB02])
        embedding = st.radio("Representación", options=list(EMBEDDINGS), format_func=_etiqueta_embedding)
        if modo == MODO_LAB03:
            servicio = _cargar(obtener_servicio_lab03, dataset)
            ensamble = st.radio("Ensamble", options=list(ENSAMBLES), format_func=_etiqueta_ensamble)
            busqueda = st.radio("Estrategia de búsqueda", options=list(BUSQUEDAS))
            st.info(
                "Se carga el pipeline que la búsqueda reajustó con TRAIN. "
                "Aquí solo se aplica: no se vuelve a entrenar."
            )
        else:
            servicio = _cargar(obtener_servicio_lab02, dataset)
            clasificador = st.radio(
                "Clasificador",
                options=["svm", "knn", "arbol"],
                format_func=_etiqueta_clasificador,
            )
            d = st.select_slider("Componentes (d)", options=list(DIMENSIONES))
        etiquetas = servicio.etiquetas_prueba()
        indice = st.selectbox(
            "Fotografía de prueba",
            options=range(len(etiquetas)),
            format_func=lambda i: etiquetas[i],
        )

    st.caption(
        f"Cada fotografía pertenece al conjunto de prueba de {BASES[dataset]} "
        f"({servicio.particion.images_test.shape[0]} imágenes). "
        "No participó del ajuste del embedding, del clasificador ni de la búsqueda."
    )

    try:
        with st.spinner("Cargando el modelo ajustado en TRAIN..."):
            if modo == MODO_LAB03:
                prediccion = servicio.predecir(indice, embedding, ensamble, busqueda)
            else:
                prediccion = servicio.predecir(indice, embedding, clasificador, int(d))
    except ModeloNoEntrenado as exc:
        st.warning("Este modelo todavía no fue generado.")
        st.code(str(exc), language="bash")
        return

    columna_foto, columna_resultado = st.columns([1, 1.4], gap="large")
    with columna_foto:
        st.image(
            servicio.imagen_prueba(indice),
            caption=prediccion.nombre_real,
            clamp=True,
            width=280,
        )
    with columna_resultado:
        _mostrar_resultado(prediccion)
        if modo == MODO_LAB03:
            _mostrar_detalle_busqueda(servicio, embedding, ensamble, busqueda)


def _cargar(fabrica, dataset: str):
    try:
        with st.spinner(f"Preparando {dataset}..."):
            return fabrica(dataset)
    except Exception as exc:  # LFW puede requerir descarga o red
        st.error(f"No se pudo preparar la base {dataset}: {exc}")
        st.stop()


def _mostrar_resultado(prediccion: Prediccion) -> None:
    if prediccion.acierto:
        st.success("El modelo identificó la cara.")
    else:
        st.error("El modelo no identificó la cara.")
    real, predicha, probabilidad = st.columns(3)
    real.markdown(f"**Identidad real**\n\n{prediccion.nombre_real}")
    predicha.markdown(f"**Identidad predicha**\n\n{prediccion.nombre_predicho}")
    probabilidad.markdown(f"**Probabilidad**\n\n{prediccion.probabilidad:.1%}")
    st.caption(prediccion.nota_probabilidad)
    st.subheader("Identidades más probables")
    tabla = pd.DataFrame(prediccion.top, columns=["identidad", "probabilidad"])
    st.bar_chart(tabla, x="identidad", y="probabilidad")
    if prediccion.probabilidades:
        with st.expander("Probabilidad de cada identidad"):
            completa = pd.DataFrame(prediccion.probabilidades, columns=["identidad", "probabilidad"])
            st.dataframe(completa, hide_index=True)


def _mostrar_detalle_busqueda(servicio: ServicioEnsambles, embedding: str, ensamble: str, busqueda: str) -> None:
    with st.expander("Hiperparámetros y métricas de esta búsqueda"):
        st.markdown("**Mejores hiperparámetros**")
        st.code(formatear_parametros(servicio.mejores_parametros(embedding, ensamble, busqueda)), language="json")
        m = servicio.metricas(embedding, ensamble, busqueda)
        if m is None:
            st.caption("Aún no hay resumen de métricas (resumen_busquedas.csv).")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("macro-F1 CV", f"{m['f1_cv']:.3f}", help=f"± {m['de_cv']:.3f} entre folds")
        c2.metric("macro-F1 TEST", f"{m['f1_test']:.3f}")
        c3.metric("accuracy TEST", f"{m['accuracy_test']:.3f}")
        c4, c5, c6 = st.columns(3)
        c4.metric("Candidatos", f"{int(m['n_candidatos'])}")
        c5.metric("Tiempo de búsqueda", f"{m['tiempo_busqueda_s']:.1f} s")
        c6.metric("Tiempo de predicción", f"{m['tiempo_prediccion_s'] * 1000:.1f} ms")


def _etiqueta_embedding(nombre: str) -> str:
    return {"pca": "PCA", "lda": "LDA", "fisherfaces": "Fisherfaces"}[nombre]


def _etiqueta_clasificador(nombre: str) -> str:
    return {"svm": "SVM", "knn": "k-NN", "arbol": "Árbol"}[nombre]


def _etiqueta_ensamble(nombre: str) -> str:
    return {"rf": "Random Forest", "ada": "AdaBoost", "gb": "Gradient Boosting"}[nombre]


main()
