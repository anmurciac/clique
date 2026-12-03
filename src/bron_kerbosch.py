from typing import Any, List, Set, Tuple

Graph = List[Set[int]]


def ordenamiento_degeneracion(adj: Graph) -> List[int]:
    """
    Calcula el ordenamiento de degeneración en tiempo lineal O(|V| + |E|)
    mediante eliminación sucesiva del vértice de menor grado (peeling).
    """
    n = len(adj)
    if n == 0:
        return []

    grados = [len(adj[v]) for v in range(n)]
    cubetas: List[Set[int]] = [set() for _ in range(n)]
    for v, g in enumerate(grados):
        cubetas[g].add(v)

    orden: List[int] = []
    eliminado = [False] * n
    min_grado = 0

    for _ in range(n):
        while not cubetas[min_grado]:
            min_grado += 1

        v = cubetas[min_grado].pop()
        eliminado[v] = True
        orden.append(v)

        for u in adj[v]:
            if not eliminado[u]:
                g_actual = grados[u]
                cubetas[g_actual].remove(u)
                grados[u] -= 1
                cubetas[g_actual - 1].add(u)
                if g_actual - 1 < min_grado:
                    min_grado = g_actual - 1

    return orden


def _bk_pivote_bb(
    adj: Graph,
    mejor_clique_ref: List[Set[int]],
    contadores: List[int],
    R: Set[int],
    P: Set[int],
    X: Set[int],
) -> None:
    """
    Núcleo recursivo de Bron-Kerbosch con pivoteo óptimo (Tomita et al., 2006)
    y poda Branch-and-Bound por cota superior (|R| + |P| <= |C*|).
    """
    contadores[0] += 1

    # Poda por cota superior: imposible superar el mejor clique encontrado
    if len(R) + len(P) <= len(mejor_clique_ref[0]):
        return

    if not P and not X:
        if len(R) > len(mejor_clique_ref[0]):
            mejor_clique_ref[0] = set(R)
        return

    # Selección del pivote u en P ∪ X que maximiza |P ∩ N(u)|
    pivote = max(P | X, key=lambda u: len(P & adj[u]))

    for v in list(P - adj[pivote]):
        # Poda dinámica dentro del bucle si P ya se redujo lo suficiente
        if len(R) + len(P) <= len(mejor_clique_ref[0]):
            break

        _bk_pivote_bb(
            adj,
            mejor_clique_ref,
            contadores,
            R | {v},
            P & adj[v],
            X & adj[v],
        )
        P.remove(v)
        X.add(v)


def resolver_bk_tomita(adj: Graph, **kwargs: Any) -> Tuple[Set[int], int]:
    """
    Variante 1: Bron-Kerbosch con pivoteo óptimo de Tomita + Branch-and-Bound.
    Complejidad temporal peor caso: O(3^(n/3)).
    """
    n = len(adj)
    if n == 0:
        return set(), 0

    mejor_clique_ref: List[Set[int]] = [set()]
    contadores = [0]

    _bk_pivote_bb(adj, mejor_clique_ref, contadores, set(), set(range(n)), set())
    return mejor_clique_ref[0], contadores[0]


def resolver_bk_eppstein(adj: Graph, **kwargs: Any) -> Tuple[Set[int], int]:
    """
    Variante 2: Bron-Kerbosch con ordenamiento por degeneración (Eppstein et al., 2010)
    + pivoteo óptimo de Tomita + Branch-and-Bound.
    Complejidad temporal peor caso: O(d * n * 3^(d/3)).
    """
    n = len(adj)
    if n == 0:
        return set(), 0

    orden = ordenamiento_degeneracion(adj)
    P = set(range(n))
    X: Set[int] = set()
    mejor_clique_ref: List[Set[int]] = [set()]
    contadores = [0]

    for v in orden:
        # Ningún vértice restante en P puede formar un clique mayor que C*
        if len(P) <= len(mejor_clique_ref[0]):
            break

        P_v = P & adj[v]
        # Poda temprana en el nivel raíz
        if 1 + len(P_v) > len(mejor_clique_ref[0]):
            _bk_pivote_bb(adj, mejor_clique_ref, contadores, {v}, P_v, X & adj[v])

        P.remove(v)
        X.add(v)

    return mejor_clique_ref[0], contadores[0]