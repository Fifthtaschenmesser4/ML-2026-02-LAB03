"""Carga de LFW. La selección de identidades la completa el alumno."""

from __future__ import annotations

import numpy as np
from src.datos.base import CargadorRostros,validar_conjunto
from src.excepciones import EtapaPendienteAlumno
from src.modelos import ConjuntoRostros
from sklearn.datasets import fetch_lfw_people
from src.config import DIR_CACHE

class CargadorLFW(CargadorRostros):
    """Fotografías de LFW con mayor diversidad de pose, luz y fondo."""

    nombre = "lfw"

    def cargar(self) -> ConjuntoRostros:
        lfw_people = fetch_lfw_people(min_faces_per_person=20, resize=0.5,data_home=str(DIR_CACHE))

        # introspect the images arrays to find the shapes (for plotting)
        n_samples, h, w = lfw_people.images.shape

        # for machine learning we use the 2 data directly (as relative pixel
        # positions info is ignored by this model)
        X = lfw_people.data

        # the label to predict is the id of the person
        y = lfw_people.target
        target_names = lfw_people.target_names

        #se identifican las identidades más frecuentes.
        dict = {}
        for i in y:
            if i in dict:
                dict[i]+=1
            else:
                dict[i] = 1 
        frecuencias = sorted(dict.items(),key= lambda item:item[1],reverse=True)
        mayores = frecuencias[:50]

        #se filtran los datos, a partir de las identidades más frecuentes
        ids_mantener = [identidad for identidad, cantidad in mayores]
        mascara = np.isin(y, ids_mantener)
        images = lfw_people.images[mascara]          # (N, H, W)
        y_filtrado = y[mascara]

        #se reindexan y, y los nombres se guardan
        ids_originales, y = np.unique(y_filtrado, return_inverse=True)
        nombres = target_names[ids_originales]       # nombres[k] = persona con etiqueta k

        #lee alto y ancho
        N, alto, ancho = images.shape
        X = images.reshape(N, -1)

        conjunto = ConjuntoRostros(            
            nombre=self.nombre,
            images=images,
            X=X,
            y=y,
            nombres_identidades=nombres,
            alto=alto,
            ancho=ancho
            )
        print(f"LFW seleccionado: N={N}, C={len(nombres)}, H={alto}, W={ancho}")
        validar_conjunto(conjunto)
        return conjunto