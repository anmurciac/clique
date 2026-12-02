import random
from typing import Any, List, Optional, Set, Tuple

Graph = List[Set[int]]


def resolver_grasp(
    adj: Graph,
    max_iter: int = 100,
    alpha: float = 0.8,
    seed: Optional[int] = None,
    **kwargs: Any,
) -> Tuple[Set[int], int]:
    """
    Metaheurística GRASP con Lista Restringida de Candidatos (RCL)
    y búsqueda local de intercambio (1, 2).
    Complejidad temporal: O(max_iter * n^2).
    """
    n = len(adj)
    if n == 0:
        return set(), 0

    rng = random.Random(seed)
    mejor_clique: Set[int] = set()
    operaciones = 0

    def construir_rcl() -> Set[int]:
        nonlocal operaciones
        C: Set[int] = set()
        P: Set[int] = set(range(n))

        while P:
            operaciones += len(P)
            grados = {v: len(adj[v] & P) for v in P}
            g_min = min(grados.values())
            g_max = max(grados.values())
            umbral = g_min + alpha * (g_max - g_min)

            rcl = [v for v, g in grados.items() if g >= umbral]
            elegido = rng.choice(rcl)
            C.add(elegido)
            P &= adj[elegido]

        return C

    def busqueda_local_1_2(clique: Set[int]) -> Set[int]:
        nonlocal operaciones
        C = set(clique)
        mejorado = True

        while mejorado:
            mejorado = False
            # Para cada u en C, buscar vértices externos conectados a C \ {u}
            for u in list(C):
                C_sin_u = C - {u}
                # Candidatos externos compatibles con todo C \ {u}
                candidatos_ext = [
                    v for v in range(n)
                    if v not in C and C_sin_u.issubset(adj[v])
                ]
                operaciones += len(candidatos_ext)

                # Buscar dos candidatos externos adyacentes entre sí
                m = len(candidatos_ext)
                for i in range(m):
                    v = candidatos_ext[i]
                    for j in range(i + 1, m):
                        w = candidatos_ext[j]
                        if w in adj[v]:
                            C.remove(u)
                            C.add(v)
                            C.add(w)
                            mejorado = True
                            break
                    if mejorado:
                        break
                if mejorado:
                    break

        return C

    for _ in range(max_iter):
        solucion = construir_rcl()
        solucion = busqueda_local_1_2(solucion)
        if len(solucion) > len(mejor_clique):
            mejor_clique = set(solucion)

    return mejor_clique, operaciones