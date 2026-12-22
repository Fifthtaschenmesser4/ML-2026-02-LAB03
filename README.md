# Laboratorio: embeddings faciales lineales

Proyecto de python de clasificación supervisada para reconocer identidades en **Olivetti** y **LFW**. Compara tres embeddings lineales (**PCA**, **LDA** y **Fisherfaces**) con tres ensambles (**Random Forest**, **AdaBoost** y **Gradient Boosting**) cuyos hiperparámetros se eligen con **GridSearchCV** y **RandomizedSearchCV**.

La pregunta de trabajo es si una fotografía nueva corresponde a una identidad ya conocida. El píxel no se compara directo: primero se obtiene un embedding lineal y después un clasificador elige la identidad.

## Requisitos

- [Conda](https://docs.conda.io/) (Miniconda o Anaconda)
- Uso académico de Olivetti y LFW, con atribución a scikit-learn y a las fuentes originales de las fotografías

## Entorno conda

No use `pip install` ni `requirements.txt`. El entorno oficial es `environment.yml`.

```bash
conda env create -f environment.yml
conda activate lab03-ml-2026-2
```

Para recrearlo:

```bash
conda env update -f environment.yml --prune
```

Los valores por defecto (semilla 42, 25 % de prueba, caché en `data/cache`) alcanzan para ejecutar el laboratorio. Si quiere cambiarlos:

```bash
cp .env.example .env
```

## Cómo ejecutar

Desde la raíz del repositorio, con el entorno activado:

```bash
python main.py busqueda-olivetti   # 18 búsquedas en Olivetti + evaluación en TEST
python main.py busqueda-lfw        # 18 búsquedas en LFW + evaluación en TEST
python main.py busquedas           # las 36 búsquedas y la comparación
python main.py comparar            # rehace tablas y figuras desde el CSV de resumen

streamlit run app.py               # rostros de prueba con cualquiera de los modelos
```

Las búsquedas son lentas: en nuestro equipo tómo cerca de 16 minutos en Olivetti y 94 minutos en LFW.

```bash
python main.py busqueda-olivetti --embedding pca --ensamble rf --busqueda Random
```

Opciones: `--embedding {pca,lda,fisherfaces}`, `--ensamble {rf,ada,gb}` y `--busqueda {Grid,Random}` (admiten varios valores). La tabla de resultados se actualiza fila a fila sin borrar lo ya calculado.

La primera ejecución descarga Olivetti y LFW en `data/cache/`. TRAIN aprende la media, las direcciones y el clasificador. TEST solo pasa por `transform` y `predict`.

Salida esperada al cargar Olivetti: `X (400, 4096)`, train `(300, 4096)`, test `(100, 4096)`.

## Qué está implementado

| Módulo | Qué hace |
| --- | --- |
| `src/datos/olivetti.py` | 400 fotos, 40 identidades, 64×64 |
| `src/datos/lfw.py` | Hasta 50 identidades con al menos 20 fotos (`resize=0.5`) |
| `src/datos/division.py` | Split estratificado, índices disjuntos |
| `src/embeddings/pca.py` | PCA ajustado solo con TRAIN; eigenfaces y varianza |
| `src/embeddings/lda.py` | LDA con `solver="svd"`; `d ≤ C−1` |
| `src/embeddings/fisherfaces.py` | PCA y después LDA, ambos ajustados en TRAIN |
| `src/embeddings/adaptador.py` | Envuelve los embeddings como pasos de un `Pipeline` de scikit-learn |
| `src/clasificadores/` | SVM lineal, k-NN (k=3) y árbol (`max_depth=8`) |
| `src/busqueda/` | Random Forest, AdaBoost, Gradient Boosting, sus espacios y las 18 búsquedas por base |
| `src/evaluacion/` | Accuracy, macro-F1, confusión, curva PCA, t-SNE, UMAP y comparación Grid/Random |
| `src/interfaz/` y `app.py` | Foto de prueba, acierto y probabilidades  |



## Interfaz

`streamlit run app.py` muestra una fotografía del conjunto de prueba. En la barra se elige:

1. La base: Olivetti o LFW.
2. El experimento: ensambles con búsqueda o clasificadores simples.
3. La representación (PCA, LDA o Fisherfaces) y el modelo: ensamble y estrategia de búsqueda, o clasificador y `d`.
4. La fotografía de prueba.

La pantalla indica si la identidad predicha coincide con la real, con qué probabilidad, las identidades más probables y los hiperparámetros ganadores y las métricas de esa búsqueda. La interfaz solo **carga** el pipeline ya entrenado: antes hay que ejecutar las búsquedas. Si falta un modelo, muestra el comando que lo genera.

## Estructura del repositorio

```
main.py                 Experimentos, tablas y figuras
app.py                  Interfaz Streamlit
environment.yml         Entorno conda
src/pipeline.py         PipelineExperimentos
src/datos/              Olivetti y LFW
src/embeddings/         PCA, LDA, Fisherfaces y adaptador sklearn
src/clasificadores/     SVM, k-NN y árbol (LAB02)
src/busqueda/           Ensambles, espacios y búsquedas Grid/Random (LAB03)
src/evaluacion/         Métricas, comparación y figuras
src/interfaz/           Predicción sobre el conjunto de prueba (LAB02 y LAB03)
data/                   Caché, modelos y CSV (generados)
figuras/                Curva, eigenfaces, mapas, confusiones y comparación
```
