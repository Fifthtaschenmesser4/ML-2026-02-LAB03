#!/usr/bin/env python3
"""Orquestador de experimentos (punto de entrada).

Uso (con el entorno conda activado):

    python main.py olivetti       # PCA y LDA sobre Olivetti; Fisherfaces avisa
    python main.py lfw            # TODO(alumno): mismo protocolo cuando exista el cargador
    python main.py experimentos   # Olivetti e intento de LFW

    python main.py busqueda-olivetti   # 18 búsquedas (3 emb × 3 ensambles × Grid/Random)
    python main.py busqueda-lfw        # 18 búsquedas sobre LFW
    python main.py busquedas           # TODAS LAS BÚSQUEDAS (36) y la comparación
    python main.py comparar            # Rehace tablas/figuras desde el CSV
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite `python main.py` sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import PipelineExperimentos  # noqa: E402
from src.busqueda.experimento import FiltroBusqueda  
from src.config import BUSQUEDAS, EMBEDDINGS, ENSAMBLES 


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experimentos de embeddings faciales lineales (LAB02).",
    )
    parser.add_argument(
        "etapa",
        choices=["olivetti", "lfw", "experimentos","busqueda-olivetti",
            "busqueda-lfw",
            "busquedas",
            "comparar"],
        help=(
            "LAB02: olivetti | lfw | experimentos. "
            "LAB03: busqueda-olivetti | busqueda-lfw | busquedas | comparar."
        )    
    )
    parser.add_argument(
        "--embedding", nargs="+", choices=EMBEDDINGS, default=list(EMBEDDINGS),
        help="Limita los embeddings (3).",
    )
    parser.add_argument(
        "--ensamble", nargs="+", choices=ENSAMBLES, default=list(ENSAMBLES),
        help="Limita los ensambles (3).",
    )
    parser.add_argument(
        "--busqueda", nargs="+", choices=BUSQUEDAS, default=list(BUSQUEDAS),
       help="Limita las estrategias (2: Grid y Random).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    pipeline = PipelineExperimentos()
    filtro = FiltroBusqueda(
        embeddings=tuple(args.embedding),
        ensambles=tuple(args.ensamble),
        busquedas=tuple(args.busqueda),
    )
    acciones = {
        "olivetti": pipeline.ejecutar_olivetti,
        "lfw": pipeline.ejecutar_lfw,
        "experimentos": pipeline.ejecutar_experimentos,
        "busqueda-olivetti": lambda: pipeline.ejecutar_busquedas_olivetti(filtro),
        "busqueda-lfw": lambda: pipeline.ejecutar_busquedas_lfw(filtro),
        "busquedas": lambda: pipeline.ejecutar_busquedas(filtro),
        "comparar": pipeline.comparar
    }
    acciones[args.etapa]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
