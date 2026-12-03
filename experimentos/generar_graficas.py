import os
import matplotlib.pyplot as plt
import pandas as pd


def procesar_resultados(
    ruta_csv: str = "resultados/metricas_crudas.csv",
    dir_salida: str = "resultados/figuras",
) -> None:
    os.makedirs(dir_salida, exist_ok=True)
    df = pd.read_csv(ruta_csv)

    # 1. Calcular tasas de éxito y timeout sobre el total de corridas
    df["es_timeout"] = (df["estado"] == "TIMEOUT").astype(int)
    tasas = (
        df.groupby(["densidad", "n", "algoritmo"])
        .agg(
            total_corridas=("estado", "count"),
            tasa_timeout_pct=("es_timeout", lambda s: s.mean() * 100.0),
        )
        .reset_index()
    )

    # 2. Tabla resumen estadístico sobre corridas completadas (estado == "OK")
    df_ok = df[df["estado"] == "OK"].copy()
    metricas_ok = (
        df_ok.groupby(["densidad", "n", "algoritmo"])
        .agg(
            corridas_ok=("estado", "count"),
            tiempo_medio_ms=("tiempo_ms", "mean"),
            tiempo_mediana_ms=("tiempo_ms", "median"),
            tiempo_std_ms=("tiempo_ms", "std"),
            ops_medias=("operaciones", "mean"),
            memoria_media_kb=("memoria_kb", "mean"),
            tamano_clique_medio=("tamano_clique", "mean"),
            gap_medio_pct=("gap_porcentaje", "mean"),
        )
        .reset_index()
    )

    resumen = pd.merge(
        tasas, metricas_ok, on=["densidad", "n", "algoritmo"], how="left"
    )
    resumen["corridas_ok"] = resumen["corridas_ok"].fillna(0).astype(int)

    ruta_tabla = os.path.join(dir_salida, "resumen_estadistico.csv")
    resumen.to_csv(ruta_tabla, index=False)
    print(f"Tabla estadística guardada en: {ruta_tabla}")

    # 3. Gráficas de Tiempo vs. Tamaño (n) en escala logarítmica por cada densidad
    densidades = sorted(df["densidad"].unique())
    estilos = {
        "Fuerza Bruta": {"marker": "o", "linestyle": "--", "color": "#d62728"},
        "Backtracking": {"marker": "s", "linestyle": "-.", "color": "#ff7f0e"},
        "BK-Tomita+BB": {"marker": "^", "linestyle": "-", "color": "#1f77b4"},
        "BK-Eppstein+BB": {"marker": "v", "linestyle": "-", "color": "#2ca02c"},
        "GRASP": {"marker": "D", "linestyle": ":", "color": "#9467bd"},
    }

    for p in densidades:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        sub = resumen[(resumen["densidad"] == p) & (resumen["corridas_ok"] > 0)]

        for alg, estilo in estilos.items():
            datos_alg = sub[sub["algoritmo"] == alg].sort_values("n")
            if datos_alg.empty:
                continue

            ax.errorbar(
                datos_alg["n"],
                datos_alg["tiempo_medio_ms"],
                yerr=datos_alg["tiempo_std_ms"].fillna(0),
                label=alg,
                marker=estilo["marker"],
                linestyle=estilo["linestyle"],
                color=estilo["color"],
                capsize=3,
                linewidth=1.8,
            )

        ax.set_yscale("log")
        ax.set_title(f"Tiempo de Ejecución vs. Tamaño del Grafo (Densidad p = {p})", fontsize=12)
        ax.set_xlabel("Número de vértices (n)", fontsize=11)
        ax.set_ylabel("Tiempo medio de ejecución [ms] (escala log)", fontsize=11)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()

        etiqueta_p = int(round(p * 100))
        ruta_fig = os.path.join(dir_salida, f"tiempo_vs_n_p{etiqueta_p}.png")
        plt.savefig(ruta_fig, dpi=300)
        plt.close(fig)
        print(f"Gráfica generada: {ruta_fig}")

    # 4. Gráfica de Brecha de Optimalidad (Gap %) de GRASP donde existe óptimo exacto
    df_grasp_gap = df_ok[
        (df_ok["algoritmo"] == "GRASP") & (df_ok["gap_porcentaje"].notna())
    ]
    if not df_grasp_gap.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        for p in densidades:
            sub_g = (
                df_grasp_gap[df_grasp_gap["densidad"] == p]
                .groupby("n")["gap_porcentaje"]
                .mean()
                .reset_index()
            )
            if not sub_g.empty:
                ax.plot(
                    sub_g["n"],
                    sub_g["gap_porcentaje"],
                    marker="o",
                    linewidth=1.8,
                    label=f"Densidad p = {p}",
                )

        ax.set_title("Brecha Relativa de Optimalidad (Gap %) de GRASP", fontsize=12)
        ax.set_xlabel("Número de vértices (n)", fontsize=11)
        ax.set_ylabel("Gap respecto al óptimo exacto [%]", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        plt.tight_layout()

        ruta_gap = os.path.join(dir_salida, "gap_grasp.png")
        plt.savefig(ruta_gap, dpi=300)
        plt.close(fig)
        print(f"Gráfica de Gap generada: {ruta_gap}")
    
    generar_graficas_complementarias(df, resumen, dir_salida, estilos)

def generar_graficas_complementarias(
    df: pd.DataFrame, resumen: pd.DataFrame, dir_salida: str, estilos: dict
) -> None:
    densidades = sorted(df["densidad"].unique())

    # 1. Operaciones Elementales / Llamadas Recursivas (Grid 2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    axes = axes.flatten()
    for idx, p in enumerate(densidades):
        ax = axes[idx]
        sub = resumen[(resumen["densidad"] == p) & (resumen["corridas_ok"] > 0)]
        for alg, est in estilos.items():
            d_alg = sub[sub["algoritmo"] == alg].sort_values("n")
            if d_alg.empty:
                continue
            ax.plot(
                d_alg["n"],
                d_alg["ops_medias"],
                label=alg,
                marker=est["marker"],
                linestyle=est["linestyle"],
                color=est["color"],
                linewidth=1.7,
                markersize=5,
            )
        ax.set_yscale("log")
        ax.set_title(f"Densidad p = {p}")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        if idx in (2, 3):
            ax.set_xlabel("Número de vértices (n)")
        if idx in (0, 2):
            ax.set_ylabel("Operaciones / Llamadas medias (escala log)")
        if idx == 0:
            ax.legend(loc="upper left")

    fig.suptitle(
        "Conteo de Operaciones Elementales y Llamadas Recursivas por Densidad",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(dir_salida, "operaciones_vs_n.png"), dpi=300)
    plt.close(fig)

    # 2. Memoria Pico Asignada [KB] (Grid 2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    axes = axes.flatten()
    for idx, p in enumerate(densidades):
        ax = axes[idx]
        sub = resumen[(resumen["densidad"] == p) & (resumen["corridas_ok"] > 0)]
        for alg, est in estilos.items():
            d_alg = sub[sub["algoritmo"] == alg].sort_values("n")
            if d_alg.empty:
                continue
            ax.plot(
                d_alg["n"],
                d_alg["memoria_media_kb"],
                label=alg,
                marker=est["marker"],
                linestyle=est["linestyle"],
                color=est["color"],
                linewidth=1.7,
                markersize=5,
            )
        ax.set_title(f"Densidad p = {p}")
        ax.grid(True, linestyle="--", alpha=0.35)
        if idx in (2, 3):
            ax.set_xlabel("Número de vértices (n)")
        if idx in (0, 2):
            ax.set_ylabel("Memoria pico media [KB]")
        if idx == 0:
            ax.legend(loc="upper left")

    fig.suptitle(
        "Consumo de Memoria Pico Asignada (tracemalloc) vs. Tamaño del Grafo",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(dir_salida, "memoria_vs_n.png"), dpi=300)
    plt.close(fig)

    # 3. Tamaño del Clique Encontrado y Tasa de Resolución en Régimen 3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    colores_p = {0.2: "#1f77b4", 0.5: "#ff7f0e", 0.65: "#2ca02c", 0.8: "#d62728"}

    for p in densidades:
        sub_ex = resumen[
            (resumen["densidad"] == p)
            & (resumen["algoritmo"] == "BK-Tomita+BB")
            & (resumen["corridas_ok"] > 0)
        ].sort_values("n")
        sub_gr = resumen[
            (resumen["densidad"] == p)
            & (resumen["algoritmo"] == "GRASP")
            & (resumen["corridas_ok"] > 0)
        ].sort_values("n")

        ax1.plot(
            sub_ex["n"],
            sub_ex["tamano_clique_medio"],
            marker="o",
            linestyle="-",
            color=colores_p[p],
            linewidth=1.9,
            label=f"Óptimo ω(G) (p={p})",
        )
        ax1.plot(
            sub_gr["n"],
            sub_gr["tamano_clique_medio"],
            marker="x",
            linestyle="--",
            color=colores_p[p],
            linewidth=1.4,
            alpha=0.85,
            label=f"GRASP (p={p})",
        )

    ax1.set_title("Crecimiento del Clique Máximo: Exacto ω(G) vs. GRASP", fontsize=11.5)
    ax1.set_xlabel("Número de vértices (n)")
    ax1.set_ylabel("Cardinalidad media del clique |C|")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(ncol=2, fontsize=8)

    reg3 = [60, 80, 100, 150, 200]
    sub_r3 = resumen[resumen["n"].isin(reg3)]
    for p, ls in [(0.65, "--"), (0.8, "-")]:
        s_bk = sub_r3[
            (sub_r3["densidad"] == p) & (sub_r3["algoritmo"] == "BK-Tomita+BB")
        ].sort_values("n")
        ax2.plot(
            s_bk["n"],
            100.0 - s_bk["tasa_timeout_pct"],
            marker="s",
            linestyle=ls,
            color=colores_p[p],
            linewidth=2,
            label=f"Exactos BK+BB (p={p})",
        )

    s_gr3 = sub_r3[
        (sub_r3["densidad"] == 0.8) & (sub_r3["algoritmo"] == "GRASP")
    ].sort_values("n")
    ax2.plot(
        s_gr3["n"],
        100.0 - s_gr3["tasa_timeout_pct"],
        marker="D",
        linestyle=":",
        color="#9467bd",
        linewidth=2.2,
        label="GRASP (todas las densidades)",
    )

    ax2.set_title("Tasa de Resolución Dentro del Límite Temporal (30 s) — Régimen 3", fontsize=11.5)
    ax2.set_xlabel("Número de vértices (n)")
    ax2.set_ylabel("Instancias completadas sin timeout [%]")
    ax2.set_ylim(-5, 108)
    ax2.set_xticks(reg3)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(os.path.join(dir_salida, "tamano_clique_y_timeouts.png"), dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    procesar_resultados()