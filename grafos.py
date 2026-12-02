import random
from typing import List, Optional, Set, Tuple

Graph = List[Set[int]]


def crear_grafo_vacio(n: int) -> Graph:
    """Crea un grafo no dirigido sin aristas de n vértices."""
    return [set() for _ in range(n)]


def agregar_arista(adj: Graph, u: int, v: int) -> None:
    """Agrega una arista no dirigida entre u y v (evitando bucles)."""
    if u != v:
        adj[u].add(v)
        adj[v].add(u)


def es_clique_valido(adj: Graph, subconjunto: Set[int]) -> bool:
    """Verifica en O(k^2) si todos los pares de vértices en subconjunto son adyacentes."""
    vertices = list(subconjunto)
    k = len(vertices)
    for i in range(k):
        u = vertices[i]
        if u < 0 or u >= len(adj):
            return False
        for j in range(i + 1, k):
            if vertices[j] not in adj[u]:
                return False
    return True


def generar_erdos_renyi(n: int, p: float, seed: Optional[int] = None) -> Graph:
    """Genera un grafo aleatorio G(n, p) de Erdős-Rényi."""
    rng = random.Random(seed)
    adj = crear_grafo_vacio(n)
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                agregar_arista(adj, u, v)
    return adj


def generar_grafo_completo(n: int) -> Graph:
    """Genera K_n donde omega(K_n) = n."""
    adj = crear_grafo_vacio(n)
    for u in range(n):
        for v in range(u + 1, n):
            agregar_arista(adj, u, v)
    return adj


def generar_bipartito_completo(a: int, b: int) -> Graph:
    """Genera K_{a,b}: grafo denso libre de triángulos donde omega = 2 (si a, b >= 1)."""
    n = a + b
    adj = crear_grafo_vacio(n)
    for u in range(a):
        for v in range(a, n):
            agregar_arista(adj, u, v)
    return adj


def generar_ciclo(n: int) -> Graph:
    """Genera un ciclo C_n (para n >= 4, omega(C_n) = 2)."""
    adj = crear_grafo_vacio(n)
    if n < 2:
        return adj
    for i in range(n):
        agregar_arista(adj, i, (i + 1) % n)
    return adj


def generar_arbol_aleatorio(n: int, seed: int = 42) -> Graph:
    """Genera un árbol aleatorio de n vértices (para n >= 2, omega = 2)."""
    rng = random.Random(seed)
    adj = crear_grafo_vacio(n)
    for v in range(1, n):
        padre = rng.randint(0, v - 1)
        agregar_arista(adj, v, padre)
    return adj


def generar_trampa_voraz(k_clique: int = 5, hojas_estrella: int = 8) -> Tuple[Graph, int]:
    """
    Construye un grafo diseñado para engañar a heurísticas voraces puras:
    - Componente 1: Estrella con un centro de grado 'hojas_estrella' (> k_clique - 1)
      conectado a hojas desconectadas entre sí (clique máximo local = 2).
    - Componente 2: Clique oculto K_{k_clique} cuyos vértices tienen grado k_clique - 1.
    Un algoritmo voraz por grado elige el centro de la estrella y queda atrapado en tamaño 2.
    """
    n_estrella = 1 + hojas_estrella
    n_total = n_estrella + k_clique
    adj = crear_grafo_vacio(n_total)

    # Estrella: vértice 0 conectado a 1..hojas_estrella
    for hoja in range(1, n_estrella):
        agregar_arista(adj, 0, hoja)

    # Clique oculto: vértices n_estrella .. n_total - 1
    for u in range(n_estrella, n_total):
        for v in range(u + 1, n_total):
            agregar_arista(adj, u, v)

    return adj, k_clique