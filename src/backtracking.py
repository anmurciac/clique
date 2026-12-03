from typing import Any, List, Set, Tuple

Graph = List[Set[int]]


def resolver_backtracking(adj: Graph, **kwargs: Any) -> Tuple[Set[int], int]:
    """
    Backtracking clásico con poda por cota superior.
    Complejidad temporal peor caso: O(2^n).
    """
    n = len(adj)
    if n == 0:
        return set(), 0

    mejor_clique: Set[int] = set()
    llamadas = 0

    def backtrack(actual: List[int], candidatos: List[int]) -> None:
        nonlocal mejor_clique, llamadas
        llamadas += 1

        # Poda por cota superior: imposible superar el mejor clique ya encontrado
        if len(actual) + len(candidatos) <= len(mejor_clique):
            return

        if not candidatos:
            if len(actual) > len(mejor_clique):
                mejor_clique = set(actual)
            return

        for idx, v in enumerate(candidatos):
            # Poda temprana dentro del bucle
            if len(actual) + (len(candidatos) - idx) <= len(mejor_clique):
                break

            # Filtrar candidatos restantes que sean vecinos de v
            nuevos_candidatos = [u for u in candidatos[idx + 1:] if u in adj[v]]
            actual.append(v)
            backtrack(actual, nuevos_candidatos)
            actual.pop()

    backtrack([], list(range(n)))
    return mejor_clique, llamadas