import random
from typing import Any, List, Optional, Set, Tuple

Graph = List[Set[int]]


def resolver_grasp(
    adj: Graph,
    max_iter: int = 100,
    alpha: float = 0.2,
    seed: Optional[int] = None,
    k: Optional[int] = None,
    **kwargs: Any,
) -> Tuple[Set[int], int]:
    """
    Metaheurística GRASP para el problema Clique.

    Fases:
        1. Construcción voraz aleatorizada mediante RCL.
        2. Búsqueda local mediante inserciones e intercambios (1, 2).
        3. Selección del mejor clique encontrado.

    Parámetros:
        adj: Lista de conjuntos de adyacencia.
        max_iter: Número máximo de iteraciones.
        alpha: Parámetro de aleatoriedad entre 0 y 1.
        seed: Semilla para reproducibilidad.
        k: Tamaño objetivo para la versión de decisión.
           Si es None, se utiliza la versión de optimización.

    Complejidad temporal:
        Construcción: O(n^3).
        Búsqueda local: O(n^4).
        Total: O(max_iter * n^4).

    Complejidad espacial auxiliar: O(n).

    Retorna:
        Mejor clique encontrado y número de consultas de adyacencia.

    Se supone que el grafo es simple y no dirigido.
    """

    if not 0 <= alpha <= 1:
        raise ValueError("alpha debe estar entre 0 y 1.")

    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter debe ser un entero positivo.")

    if k is not None and (not isinstance(k, int) or k < 1):
        raise ValueError("k debe ser un entero positivo.")

    n = len(adj)

    if n == 0:
        return set(), 0

    rng = random.Random(seed)

    mejor_clique: Set[int] = set()

    operaciones = 0

    # --------------------------------------------------
    # Funciones auxiliares
    # --------------------------------------------------

    def son_adyacentes(u: int, v: int) -> bool:
        """
        Comprueba si dos vértices son adyacentes y
        contabiliza la operación.
        """
        nonlocal operaciones

        operaciones += 1

        return v in adj[u]

    def compatible(v: int, clique: Set[int]) -> bool:
        """
        Comprueba si v es adyacente a todos los
        vértices del clique.
        """
        return all(
            son_adyacentes(v, u)
            for u in clique
        )

    # --------------------------------------------------
    # Fase 1: Construcción voraz aleatorizada
    # --------------------------------------------------

    def construir_rcl() -> Set[int]:

        C: Set[int] = set()

        P: Set[int] = set(range(n))

        while P:

            # Calcular el grado residual de cada candidato:
            # g(v) = |P intersección N(v)|

            grados = {
                v: sum(
                    son_adyacentes(v, u)
                    for u in P
                )
                for v in P
            }

            g_min = min(grados.values())

            g_max = max(grados.values())

            # Umbral de acuerdo con el documento:
            # alpha = 0: construcción voraz.
            # alpha = 1: construcción aleatoria.

            umbral = g_max - alpha * (g_max - g_min)

            # Construcción de la lista restringida
            # de candidatos.

            rcl = [
                v for v, g in grados.items()
                if g >= umbral
            ]

            # Selección aleatoria dentro de la RCL.

            elegido = rng.choice(rcl)

            # Incorporar el vértice al clique.

            C.add(elegido)

            # Actualizar los candidatos compatibles:
            # P = P intersección N(elegido).

            P = {
                v for v in P
                if son_adyacentes(elegido, v)
            }

        return C

    # --------------------------------------------------
    # Fase 2: Búsqueda local
    # --------------------------------------------------

    def busqueda_local_1_2(
        clique: Set[int]
    ) -> Set[int]:

        C = set(clique)

        mejorado = True

        while mejorado:

            mejorado = False

            # ------------------------------------------
            # Movimiento 1: Inserción directa
            # ------------------------------------------

            for v in range(n):

                if v not in C and compatible(v, C):

                    C.add(v)

                    mejorado = True

                    break

            # Si encontramos una inserción válida,
            # reiniciamos la búsqueda local.

            if mejorado:
                continue

            # ------------------------------------------
            # Movimiento 2: Intercambio (1, 2)
            # ------------------------------------------

            for u in list(C):

                # Eliminar temporalmente un vértice.

                C_sin_u = C - {u}

                # Identificar los vértices externos
                # compatibles con C sin u.

                candidatos_ext = [
                    v for v in range(n)
                    if v not in C
                    and compatible(v, C_sin_u)
                ]

                # Buscar dos candidatos externos
                # que sean adyacentes entre sí.

                m = len(candidatos_ext)

                for i in range(m):

                    v = candidatos_ext[i]

                    for j in range(i + 1, m):

                        w = candidatos_ext[j]

                        if son_adyacentes(v, w):

                            # Eliminar un vértice.

                            C.remove(u)

                            # Incorporar dos vértices.

                            C.add(v)

                            C.add(w)

                            mejorado = True

                            break

                    if mejorado:
                        break

                if mejorado:
                    break

        return C

    # --------------------------------------------------
    # Fase 3: Procedimiento principal de GRASP
    # --------------------------------------------------

    for _ in range(max_iter):

        # Construcción de un clique maximal.

        solucion = construir_rcl()

        # Mejoramiento mediante búsqueda local.

        solucion = busqueda_local_1_2(solucion)

        # Actualizar la mejor solución encontrada.

        if len(solucion) > len(mejor_clique):

            mejor_clique = set(solucion)

        # Terminación anticipada para la versión
        # de decisión.

        if k is not None and len(mejor_clique) >= k:

            return mejor_clique, operaciones

    return mejor_clique, operaciones


# ------------------------------------------------------
# Versión de decisión del problema Clique
# ------------------------------------------------------

def resolver_grasp_decision(
    adj: Graph,
    k: int,
    max_iter: int = 100,
    alpha: float = 0.2,
    seed: Optional[int] = None,
) -> Tuple[Optional[bool], Set[int], int]:
    """
    Versión heurística de decisión para el problema Clique.

    Retorna:
        True: Existe un clique de tamaño al menos k.

        False: Se demuestra que no existe, porque k > n.

        None: Resultado no concluyente.

    También retorna el mejor clique encontrado y
    el número de consultas de adyacencia.
    """

    if not isinstance(k, int) or k < 1:
        raise ValueError("k debe ser un entero positivo.")

    if not 0 <= alpha <= 1:
        raise ValueError("alpha debe estar entre 0 y 1.")

    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter debe ser un entero positivo.")

    if k > len(adj):

        return False, set(), 0

    mejor_clique, operaciones = resolver_grasp(
        adj,
        max_iter=max_iter,
        alpha=alpha,
        seed=seed,
        k=k
    )

    if len(mejor_clique) >= k:

        return True, mejor_clique, operaciones

    return None, mejor_clique, operaciones