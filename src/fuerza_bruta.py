from itertools import combinations
from typing import Any, List, Set, Tuple

Graph = List[Set[int]]


def resolver_fuerza_bruta(adj: Graph, **kwargs: Any) -> Tuple[Set[int], int]:
    """
    Encuentra el clique máximo evaluando subconjuntos por tamaño descendente.
    Complejidad temporal peor caso: O(2^n * n^2).
    """
    n = len(adj)
    if n == 0:
        return set(), 0

    vertices = range(n)
    operaciones = 0

    for k in range(n, 0, -1):
        for subconjunto in combinations(vertices, k):
            operaciones += 1
            es_clique = True
            for i in range(k):
                u = subconjunto[i]
                for j in range(i + 1, k):
                    if subconjunto[j] not in adj[u]:
                        es_clique = False
                        break
                if not es_clique:
                    break
            if es_clique:
                return set(subconjunto), operaciones

    return set(), operaciones