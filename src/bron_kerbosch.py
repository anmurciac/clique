from typing import Any, List, Set, Tuple

Graph = List[Set[int]]


def resolver_bron_kerbosch(adj: Graph, **kwargs: Any) -> Tuple[Set[int], int]:
    """
    Algoritmo de Bron-Kerbosch con pivoteo óptimo (Tomita et al., 2006).
    Complejidad temporal peor caso: O(3^(n/3)) ≈ O(1.442^n).
    """
    n = len(adj)
    if n == 0:
        return set(), 0

    mejor_clique: Set[int] = set()
    llamadas = 0

    def bk_pivote(R: Set[int], P: Set[int], X: Set[int]) -> None:
        nonlocal mejor_clique, llamadas
        llamadas += 1

        if not P and not X:
            if len(R) > len(mejor_clique):
                mejor_clique = set(R)
            return

        # Elegir pivote u en P ∪ X que maximiza |P ∩ N(u)|
        pivote = max(P | X, key=lambda u: len(P & adj[u]))

        # Iterar solo sobre los vértices de P que NO son vecinos del pivote
        for v in list(P - adj[pivote]):
            bk_pivote(R | {v}, P & adj[v], X & adj[v])
            P.remove(v)
            X.add(v)

    bk_pivote(set(), set(range(n)), set())
    return mejor_clique, llamadas