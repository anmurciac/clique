import pytest

from src.backtracking import resolver_backtracking
from src.bron_kerbosch import resolver_bk_eppstein, resolver_bk_tomita
from src.fuerza_bruta import resolver_fuerza_bruta
from src.grafos import (
    crear_grafo_vacio,
    es_clique_valido,
    generar_erdos_renyi,
    grafo_arbol_estrella,
    grafo_bipartito_completo,
    grafo_ciclo,
    grafo_completo,
    grafo_trampa_voraz,
)
from src.grasp import resolver_grasp

ALGORITMOS_EXACTOS = [
    pytest.param(resolver_fuerza_bruta, id="FuerzaBruta"),
    pytest.param(resolver_backtracking, id="Backtracking"),
    pytest.param(resolver_bk_tomita, id="BK_Tomita_BB"),
    pytest.param(resolver_bk_eppstein, id="BK_Eppstein_BB"),
]

TODOS_LOS_ALGORITMOS = ALGORITMOS_EXACTOS + [
    pytest.param(resolver_grasp, id="GRASP"),
]


# --- 1. Pruebas de casos límite y topologías conocidas ---

@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_sin_vertices(algoritmo):
    adj = crear_grafo_vacio(0)
    clique, ops = algoritmo(adj, max_iter=20, seed=42)
    assert clique == set()
    assert ops == 0


@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_un_vertice(algoritmo):
    adj = crear_grafo_vacio(1)
    clique, _ = algoritmo(adj, max_iter=20, seed=42)
    assert clique == {0}
    assert es_clique_valido(adj, clique)


@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_nulo_sin_aristas(algoritmo):
    adj = crear_grafo_vacio(10)
    clique, _ = algoritmo(adj, max_iter=20, seed=42)
    assert len(clique) == 1
    assert es_clique_valido(adj, clique)


@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_completo(algoritmo):
    n = 12
    adj = grafo_completo(n)
    clique, _ = algoritmo(adj, max_iter=20, seed=42)
    assert len(clique) == n
    assert clique == set(range(n))


@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_bipartito_completo_sin_triangulos(algoritmo):
    adj = grafo_bipartito_completo(6, 6)
    clique, _ = algoritmo(adj, max_iter=30, seed=42)
    assert len(clique) == 2
    assert es_clique_valido(adj, clique)


@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_ciclo_y_arbol(algoritmo):
    adj_ciclo = grafo_ciclo(10)
    clique_c, _ = algoritmo(adj_ciclo, max_iter=30, seed=42)
    assert len(clique_c) == 2
    assert es_clique_valido(adj_ciclo, clique_c)

    adj_arbol = grafo_arbol_estrella(12)
    clique_a, _ = algoritmo(adj_arbol, max_iter=30, seed=42)
    assert len(clique_a) == 2
    assert es_clique_valido(adj_arbol, clique_a)


@pytest.mark.parametrize("algoritmo", TODOS_LOS_ALGORITMOS)
def test_grafo_trampa_voraz(algoritmo):
    k_esperado = 5
    adj = grafo_trampa_voraz(tamano_clique_oculto=k_esperado)
    clique, _ = algoritmo(adj, max_iter=50, alpha=0.8, seed=42)
    assert len(clique) == k_esperado
    assert es_clique_valido(adj, clique)


# --- 2. Prueba de consistencia cruzada en grafos aleatorios ---

@pytest.mark.parametrize("semilla", range(20))
@pytest.mark.parametrize("densidad", [0.2, 0.5, 0.65, 0.8])
def test_consistencia_cruzada_erdos_renyi(semilla, densidad):
    n = 12
    adj = generar_erdos_renyi(n=n, p=densidad, seed=100 + semilla)

    c_fb, ops_fb = resolver_fuerza_bruta(adj)
    c_bt, ops_bt = resolver_backtracking(adj)
    c_tomita, ops_tomita = resolver_bk_tomita(adj)
    c_eppstein, ops_eppstein = resolver_bk_eppstein(adj)
    c_grasp, ops_grasp = resolver_grasp(adj, max_iter=50, alpha=0.8, seed=semilla)

    for c in (c_fb, c_bt, c_tomita, c_eppstein, c_grasp):
        assert es_clique_valido(adj, c)

    # Los cuatro algoritmos exactos deben coincidir estrictamente en el óptimo
    assert len(c_fb) == len(c_bt) == len(c_tomita) == len(c_eppstein)

    # La metaheurística nunca puede superar el óptimo exacto ni ser menor a 1
    assert 1 <= len(c_grasp) <= len(c_eppstein)

    assert all(ops > 0 for ops in (ops_fb, ops_bt, ops_tomita, ops_eppstein, ops_grasp))