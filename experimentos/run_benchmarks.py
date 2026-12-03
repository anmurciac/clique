import csv
import multiprocessing as mp
import os
import sys
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.backtracking import resolver_backtracking
from src.bron_kerbosch import resolver_bk_eppstein, resolver_bk_tomita
from src.fuerza_bruta import resolver_fuerza_bruta
from src.grafos import es_clique_valido, generar_erdos_renyi
from src.grasp import resolver_grasp

Graph = List[Set[int]]

# --- Configuración del Diseño Experimental ---
TIMEOUT_SEGUNDOS = 30.0
INSTANCIAS_POR_CONFIG = 10
REPETICIONES_GRASP = 5
DENSIDADES = [0.2, 0.5, 0.65, 0.8]

# Regímenes de tamaño n según viabilidad asintótica
REGIMEN_1 = [8, 10, 12, 14, 16, 18, 20, 22]      # Los 5 algoritmos (incluye Fuerza Bruta)
REGIMEN_2 = [25, 30, 35, 40, 50]                 # Backtracking, BK-Tomita+BB, BK-Eppstein+BB, GRASP
REGIMEN_3 = [60, 80, 100, 150, 200]              # BK-Tomita+BB, BK-Eppstein+BB, GRASP

TODOS_LOS_N = REGIMEN_1 + REGIMEN_2 + REGIMEN_3

ALGORITMOS: Dict[str, Callable[..., Tuple[Set[int], int]]] = {
    "Fuerza Bruta": resolver_fuerza_bruta,
    "Backtracking": resolver_backtracking,
    "BK-Tomita+BB": resolver_bk_tomita,
    "BK-Eppstein+BB": resolver_bk_eppstein,
    "GRASP": resolver_grasp,
}


def _worker_ejecucion(
    func: Callable[..., Tuple[Set[int], int]],
    adj: Graph,
    kwargs: Dict[str, Any],
    cola: mp.Queue,
) -> None:
    """Ejecuta un algoritmo en un proceso aislado midiendo tiempo y memoria pico."""
    tracemalloc.start()
    t_inicio = time.perf_counter()
    clique, ops = func(adj, **kwargs)
    t_fin = time.perf_counter()
    _, memoria_pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tiempo_ms = (t_fin - t_inicio) * 1000.0
    memoria_kb = memoria_pico / 1024.0
    cola.put((clique, ops, tiempo_ms, memoria_kb))


def ejecutar_con_timeout(
    func: Callable[..., Tuple[Set[int], int]],
    adj: Graph,
    timeout: float,
    **kwargs: Any,
) -> Tuple[str, Optional[Set[int]], Optional[int], Optional[float], Optional[float]]:
    """
    Lanza el algoritmo en un subproceso y aborta limpiamente si supera `timeout` segundos.
    Retorna: (estado, clique, ops, tiempo_ms, memoria_kb)
    """
    cola: mp.Queue = mp.Queue()
    proceso = mp.Process(target=_worker_ejecucion, args=(func, adj, kwargs, cola))
    proceso.start()
    proceso.join(timeout)

    if proceso.is_alive():
        proceso.terminate()
        proceso.join()
        return "TIMEOUT", None, None, timeout * 1000.0, None

    if not cola.empty():
        clique, ops, tiempo_ms, memoria_kb = cola.get()
        return "OK", clique, ops, tiempo_ms, memoria_kb

    return "ERROR", None, None, None, None


def algoritmo_aplica(nombre: str, n: int) -> bool:
    """Define qué algoritmos se evalúan en cada rango de tamaño n."""
    if nombre == "Fuerza Bruta":
        return n in REGIMEN_1
    if nombre == "Backtracking":
        return n in (REGIMEN_1 + REGIMEN_2)
    return True  # BK-Tomita+BB, BK-Eppstein+BB y GRASP se evalúan en todos los regímenes


def ejecutar_experimentos(ruta_salida: str = "resultados/metricas_crudas.csv") -> None:
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)

    # Warm-up preliminar para estabilizar caché e intérprete
    grafo_warmup = generar_erdos_renyi(10, 0.5, seed=0)
    resolver_bk_tomita(grafo_warmup)
    resolver_bk_eppstein(grafo_warmup)
    resolver_grasp(grafo_warmup, max_iter=10, seed=0)

    campos = [
        "n",
        "densidad",
        "instancia_id",
        "algoritmo",
        "repeticion",
        "estado",
        "tamano_clique",
        "optimo_referencia",
        "gap_porcentaje",
        "tiempo_ms",
        "memoria_kb",
        "operaciones",
    ]

    with open(ruta_salida, mode="w", newline="", encoding="utf-8") as archivo_csv:
        writer = csv.DictWriter(archivo_csv, fieldnames=campos)
        writer.writeheader()

        for p in DENSIDADES:
            for n in TODOS_LOS_N:
                print(f"\n=== Evaluando n={n}, densidad p={p} ===")

                for inst_id in range(INSTANCIAS_POR_CONFIG):
                    semilla_grafo = 10000 * int(round(p * 100)) + 100 * n + inst_id
                    adj = generar_erdos_renyi(n=n, p=p, seed=semilla_grafo)
                    optimo_exacto: Optional[int] = None

                    # Evaluar primero los exactos para obtener el óptimo de referencia w(G)
                    orden_ejecucion = [
                        "BK-Eppstein+BB",
                        "BK-Tomita+BB",
                        "Backtracking",
                        "Fuerza Bruta",
                        "GRASP",
                    ]

                    for nombre_alg in orden_ejecucion:
                        if not algoritmo_aplica(nombre_alg, n):
                            continue

                        func = ALGORITMOS[nombre_alg]
                        repeticiones = REPETICIONES_GRASP if nombre_alg == "GRASP" else 1

                        for rep in range(repeticiones):
                            kwargs = (
                                {"max_iter": 100, "alpha": 0.8, "seed": 500 + rep}
                                if nombre_alg == "GRASP"
                                else {}
                            )

                            estado, clique, ops, t_ms, mem_kb = ejecutar_con_timeout(
                                func, adj, TIMEOUT_SEGUNDOS, **kwargs
                            )

                            tam_clique: Optional[int] = None
                            gap: Optional[float] = None

                            if estado == "OK" and clique is not None:
                                assert es_clique_valido(adj, clique), (
                                    f"Clique inválido en {nombre_alg}"
                                )
                                tam_clique = len(clique)

                                if nombre_alg != "GRASP":
                                    if optimo_exacto is not None:
                                        assert tam_clique == optimo_exacto, (
                                            f"Discrepancia entre exactos en n={n}, p={p}, "
                                            f"inst={inst_id}: {nombre_alg} halló {tam_clique} "
                                            f"vs {optimo_exacto}"
                                        )
                                    optimo_exacto = tam_clique
                                    gap = 0.0
                                elif optimo_exacto is not None and optimo_exacto > 0:
                                    gap = ((optimo_exacto - tam_clique) / optimo_exacto) * 100.0

                            writer.writerow({
                                "n": n,
                                "densidad": p,
                                "instancia_id": inst_id,
                                "algoritmo": nombre_alg,
                                "repeticion": rep,
                                "estado": estado,
                                "tamano_clique": tam_clique if tam_clique is not None else "",
                                "optimo_referencia": (
                                    optimo_exacto if optimo_exacto is not None else ""
                                ),
                                "gap_porcentaje": f"{gap:.4f}" if gap is not None else "",
                                "tiempo_ms": f"{t_ms:.4f}" if t_ms is not None else "",
                                "memoria_kb": f"{mem_kb:.2f}" if mem_kb is not None else "",
                                "operaciones": ops if ops is not None else "",
                            })
                            archivo_csv.flush()

                    print(
                        f"  Instancia {inst_id + 1}/{INSTANCIAS_POR_CONFIG} "
                        f"completada (ω={optimo_exacto if optimo_exacto is not None else 'N/A'})"
                    )


if __name__ == "__main__":
    mp.freeze_support()
    ejecutar_experimentos()