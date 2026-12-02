import os
import matplotlib.pyplot as plt
import pandas as pd


def procesar_resultados(
    ruta_csv: str = "resultados/metricas_crudas.csv",
    dir_salida: str = "resultados/figuras",
) -> None:
    os.makedirs(dir_salida, exist_ok=True)
    df = pd.read_csv(ruta_csv)

    # Filtrar corridas completadas sin timeout para estadísticas de tiempo/memoria
    df_ok = df[df["estado"] == "OK"].copy()

    # 1. Tabla resumen estadístico (Media, Mediana, Desviación Estándar)
    resumen = (
        df_ok.groupby(["densidad", "n", "algoritmo"])
        .agg(
            corridas_ok=("estado", "count"),
            tiempo_medio_ms=("tiempo_ms", "mean"),
            tiempo_mediana_ms=("tiempo_ms", "median"),
            tiempo_std_ms=("tiempo_ms", "std"),
            ops_medias=("operaciones", "mean"),
            memoria_media_kb=("memoria_kb", "mean"),
            gap_medio_pct=("gap_porcentaje", "mean"),
        )
        .reset_index()
    )
    ruta_tabla = os.path.join(dir_salida, "resumen_estadistico.csv")
    resumen.to_csv(ruta_tabla, index=False)
    print(f"Tabla estadística guardada en: {ruta_tabla}")

    # 2. Gráficas de Tiempo vs. Tamaño (n) en escala logarítmica por cada densidad
    densidades = sorted(df["densidad"].unique())
    estilos = {
        "Fuerza Bruta": {"marker": "o", "linestyle": "--"},
        "Backtracking": {"marker": "s", "linestyle": "-."},
        "Bron-Kerbosch": {"marker": "^", "linestyle": "-"},
        "GRASP": {"marker": "D", "linestyle": ":"},
    }

    for p in densidades:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        sub = resumen[resumen["densidad"] == p]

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

        ruta_fig = os.path.join(dir_salida, f"tiempo_vs_n_p{int(p * 10)}.png")
        plt.savefig(ruta_fig, dpi=300)
        plt.close(fig)
        print(f"Gráfica generada: {ruta_fig}")

    # 3. Gráfica de Brecha de Optimalidad (Gap %) de GRASP donde existe óptimo exacto
    df_grasp_gap = df_ok[
        (df_ok["algoritmo"] == "GRASP") & (df_ok["gap_porcentaje"].notna())
    ]
    if not df_grasp_gap.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        for p in densidades:
            sub_g = (
                df_grasp_gap[df_grasp_gap["densidad"] == p]
                .groupby("n")["gap_porcentaje"]
                .mean()
                .reset_index()
            )
            ax.plot(sub_g["n"], sub_g["gap_porcentaje"], marker="o", label=f"Densidad p = {p}")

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


if __name__ == "__main__":
    procesar_resultados()