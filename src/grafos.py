import random
from typing import List, Optional, Set

Graph = List[Set[int]]


def crear_grafo_vacio(n: int) -> Graph:
    """Crea un grafo de n vértices sin aristas (E = ∅)."""
    return [set() for _ in range(n)]


def agregar_arista(adj: Graph, u: int, v: int) -> None:
    """Agrega una arista no dirigida entre u y v (evitando bucles)."""
    if u != v:
        adj[u].add(v)
        adj[v].add(u)


def es_clique_valido(adj: Graph, subconjunto: Set[int]) -> bool:
    """Verifica en O(k^2) si todos los vértices en subconjunto son adyacentes entre sí."""
    n = len(adj)
    for u in subconjunto:
        if u < 0 or u >= n:
            return False
    vertices = list(subconjunto)
    k = len(vertices)
    for i in range(k):
        for j in range(i + 1, k):
            if vertices[j] not in adj[vertices[i]]:
                return False
    return True


def generar_erdos_renyi(n: int, p: float, seed: Optional[int] = None) -> Graph:
    """Genera un grafo aleatorio no dirigido bajo el modelo G(n, p)."""
    rng = random.Random(seed)
    adj = crear_grafo_vacio(n)
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                agregar_arista(adj, u, v)
    return adj


def grafo_completo(n: int) -> Graph:
    """Grafo completo K_n. Clique máximo esperado: n."""
    adj = crear_grafo_vacio(n)
    for u in range(n):
        for v in range(u + 1, n):
            agregar_arista(adj, u, v)
    return adj


def grafo_bipartito_completo(m: int, k: int) -> Graph:
    """Grafo bipartito completo K_{m,k}. Libre de triángulos; clique máximo: 2 (si m,k >= 1)."""
    n = m + k
    adj = crear_grafo_vacio(n)
    for u in range(m):
        for v in range(m, n):
            agregar_arista(adj, u, v)
    return adj


def grafo_ciclo(n: int) -> Graph:
    """Grafo ciclo C_n (para n >= 4, clique máximo: 2; para n = 3, clique máximo: 3)."""
    adj = crear_grafo_vacio(n)
    if n < 2:
        return adj
    for i in range(n):
        agregar_arista(adj, i, (i + 1) % n)
    return adj


def grafo_arbol_estrella(n: int) -> Graph:
    """Árbol estrella S_{n-1}: nodo 0 conectado a n-1 hojas. Clique máximo: 2 (si n >= 2)."""
    adj = crear_grafo_vacio(n)
    for v in range(1, n):
        agregar_arista(adj, 0, v)
    return adj


def grafo_trampa_voraz(tamano_clique_oculto: int = 5) -> Graph:
    """
    Construye un grafo diseñado para engañar heurísticas puramente voraces:
    - Componente A: Un nodo central (0) conectado a (tamano_clique_oculto + 3) hojas aisladas.
      Tiene el grado máximo del grafo, pero su clique máximo es apenas de tamaño 2.
    - Componente B: Un clique oculto K_k cuyos vértices tienen grado k - 1.
    Clique máximo esperado: tamano_clique_oculto.
    """
    num_hojas = tamano_clique_oculto + 3
    inicio_clique = 1 + num_hojas
    n = inicio_clique + tamano_clique_oculto
    adj = crear_grafo_vacio(n)

    # Componente A: Estrella de grado alto
    for hoja in range(1, inicio_clique):
        agregar_arista(adj, 0, hoja)

    # Componente B: Clique oculto K_k
    for u in range(inicio_clique, n):
        for v in range(u + 1, n):
            agregar_arista(adj, u, v)

    return adj