"""
app.py – CVRP / Flujo capacitado Florida Bebidas · Provincia de Heredia
Streamlit + SciPy MILP | UCR · Modelos de Optimización

La app resuelve nuevamente el modelo cada vez que cambian los datos editables:
- demanda por cantón
- capacidad por camión
- parámetros operativos de tiempo

Modelo implementado:
y(i,j) = cantidad de camiones en el arco i -> j, entero no negativo
f(i,j) = pallets transportados en el arco i -> j, continuo no negativo

Min Z = sum dist(i,j) * y(i,j)

Restricciones:
1. Balance de camiones: entran - salen = 0
2. Balance de carga: entra - sale = demanda del cantón
3. El CD despacha toda la demanda
4. Capacidad / Gran M: f(i,j) <= capacidad * y(i,j)
5. Sin arcos i -> i
"""

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.optimize import Bounds, LinearConstraint, milp


# ─────────────────────────────────────────────────────────────
# CONFIGURACIÓN VISUAL
# ─────────────────────────────────────────────────────────────

C1 = "#F6FFEA"
C2 = "#FFDE96"
C3 = "#FA855A"
C4 = "#C93638"
C5 = "#62C4DA"
AZUL = "#1F3763"


st.set_page_config(
    page_title="CVRP Heredia | Florida Bebidas",
    page_icon="🚚",
    layout="wide",
)


def inject_css():
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {C1};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {C2};
        }}
        .hero {{
            background: linear-gradient(135deg, {C4}, {C3});
            padding: 22px 30px;
            border-radius: 16px;
            color: white;
            margin-bottom: 20px;
            box-shadow: 0 3px 12px rgba(0,0,0,.12);
        }}
        .hero h1 {{
            margin: 0;
            font-size: 2.2rem;
        }}
        .hero p {{
            margin: 6px 0 0;
            opacity: .95;
        }}
        .metric-card {{
            background: white;
            border-left: 6px solid {C3};
            border-radius: 14px;
            padding: 16px 18px;
            margin-bottom: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,.08);
        }}
        .metric-card h2 {{
            margin: 0;
            color: {AZUL};
            font-size: 2rem;
        }}
        .metric-card p {{
            margin: 2px 0 0;
            color: #555;
            font-size: .9rem;
        }}
        .section-title {{
            background: linear-gradient(90deg, {AZUL}, {C3});
            color: white;
            padding: 10px 16px;
            border-radius: 10px;
            font-weight: 700;
            margin: 20px 0 12px;
        }}
        .note {{
            background: white;
            border-left: 5px solid {C5};
            border-radius: 12px;
            padding: 14px 16px;
            margin: 12px 0;
            color: #333;
            box-shadow: 0 1px 6px rgba(0,0,0,.06);
        }}
        .route-box {{
            background: white;
            border-left: 5px solid {C5};
            border-radius: 12px;
            padding: 12px 14px;
            margin: 7px 0;
            box-shadow: 0 1px 6px rgba(0,0,0,.06);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def section(title: str):
    st.markdown(f'<div class="section-title">📌 {title}</div>', unsafe_allow_html=True)


def card(value: str, label: str, color: str = C3):
    st.markdown(
        f"""
        <div class="metric-card" style="border-left-color:{color};">
            <h2>{value}</h2>
            <p>{label}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# DATOS BASE HEREDIA
# ─────────────────────────────────────────────────────────────

NODOS = {
    0: "CD Heredia",
    1: "Heredia",
    2: "Barva",
    3: "Santo Domingo",
    4: "Santa Bárbara",
    5: "San Rafael",
    6: "San Isidro",
    7: "Belén",
    8: "Flores",
    9: "San Pablo",
    10: "Sarapiquí",
}

DEMANDA_BASE = {
    0: 0,
    1: 99,
    2: 36,
    3: 35,
    4: 29,
    5: 36,
    6: 17,
    7: 17,
    8: 16,
    9: 23,
    10: 51,
}

DEMANDA_PRODUCTO_BASE = {
    1: {"Imperial": 49, "Pilsen": 25, "Tropical": 25},
    2: {"Imperial": 18, "Pilsen": 9, "Tropical": 9},
    3: {"Imperial": 17, "Pilsen": 9, "Tropical": 9},
    4: {"Imperial": 15, "Pilsen": 7, "Tropical": 7},
    5: {"Imperial": 18, "Pilsen": 9, "Tropical": 9},
    6: {"Imperial": 9, "Pilsen": 4, "Tropical": 4},
    7: {"Imperial": 9, "Pilsen": 4, "Tropical": 4},
    8: {"Imperial": 8, "Pilsen": 4, "Tropical": 4},
    9: {"Imperial": 11, "Pilsen": 6, "Tropical": 6},
    10: {"Imperial": 25, "Pilsen": 13, "Tropical": 13},
}

DIST_RAW = np.array([
    [0.0,  0.0,  3.0,  5.0,  7.0,  5.0, 11.0, 10.0,  5.0,  5.0, 69.0],
    [0.0,  0.0,  3.0,  5.0,  7.0,  5.0, 11.0, 10.0,  5.0,  5.0, 69.0],
    [3.0,  3.0,  0.0,  7.0,  5.0,  5.0, 10.0, 11.0,  5.0,  7.0, 67.0],
    [5.0,  5.0,  7.0,  0.0, 12.0,  5.0,  9.0, 14.0, 10.0,  0.0, 71.0],
    [7.0,  7.0,  5.0, 12.0,  0.0, 10.0, 14.0,  9.0,  5.0, 12.0, 65.0],
    [5.0,  5.0,  5.0,  5.0, 10.0,  0.0,  5.0, 15.0, 10.0,  5.0, 66.0],
    [11.0, 11.0,10.0,  9.0, 14.0,  5.0,  0.0, 20.0, 15.0,  9.0, 63.0],
    [10.0, 10.0,11.0, 14.0,  9.0, 15.0, 20.0,  0.0,  5.0, 14.0, 74.0],
    [5.0,  5.0,  5.0, 10.0,  5.0, 10.0, 15.0,  5.0,  0.0, 10.0, 70.0],
    [5.0,  5.0,  7.0,  0.0, 12.0,  5.0,  9.0, 14.0, 10.0,  0.0, 71.0],
    [69.0,69.0, 67.0, 71.0, 65.0, 66.0, 63.0, 74.0, 70.0, 71.0,  0.0],
], dtype=float)


# Coordenadas aproximadas SOLO para visualización de red.
# La optimización usa únicamente la matriz de distancias oficial.
POSICIONES = {
    0: (0.00, 0.00),     # CD Heredia
    1: (0.45, 0.10),     # Heredia
    2: (-0.80, 0.45),    # Barva
    3: (1.35, -0.10),    # Santo Domingo
    4: (-1.55, 0.65),    # Santa Bárbara
    5: (0.20, 0.95),     # San Rafael
    6: (0.70, 1.45),     # San Isidro
    7: (-1.20, -0.75),   # Belén
    8: (-0.85, -0.35),   # Flores
    9: (0.90, -0.05),    # San Pablo
    10: (3.10, 1.75),    # Sarapiquí
}

AMPL_MOD = """# ============================================================
# cvrp_heredia.mod – Capacitated Vehicle Routing Problem
# Florida Bebidas – Provincia de Heredia
# ============================================================

set NODES;
set ARCS within {NODES, NODES};

param dist {ARCS} >= 0;
param demand {NODES} >= 0;
param capacity := 24;
param total_demand := sum {i in NODES} demand[i];

var y {ARCS} integer >= 0;   # cantidad de camiones en arco i -> j
var f {ARCS} >= 0;           # pallets transportados en arco i -> j

minimize TotalDist:
    sum {(i,j) in ARCS} dist[i,j] * y[i,j];

# R1: Balance de camiones
subject to TruckBalance {k in NODES}:
    sum {(i,k) in ARCS} y[i,k] - sum {(k,j) in ARCS} y[k,j] = 0;

# R2: Balance de pallets
subject to LoadBalance {k in NODES diff {0}}:
    sum {(i,k) in ARCS} f[i,k] - sum {(k,j) in ARCS} f[k,j] = demand[k];

# R3: El CD despacha toda la demanda
subject to DepotOut:
    sum {(0,j) in ARCS} f[0,j] = total_demand;

# R4: Capacidad / Gran M
subject to Capacity {(i,j) in ARCS}:
    f[i,j] <= capacity * y[i,j];
"""


# ─────────────────────────────────────────────────────────────
# SOLVER MILP EXACTO
# ─────────────────────────────────────────────────────────────

def solve_milp(demand: Dict[int, float], capacity: float, time_limit: int = 120, gap: float = 0.0):
    nodes = list(NODOS.keys())
    arcs = [(i, j) for i in nodes for j in nodes if i != j]
    n_arcs = len(arcs)
    n_vars = 2 * n_arcs

    # Variables: primero y_ij = camiones enteros, luego f_ij = pallets
    c = np.zeros(n_vars)
    for idx, (i, j) in enumerate(arcs):
        c[idx] = DIST_RAW[i, j]

    integrality = np.zeros(n_vars)
    integrality[:n_arcs] = 1  # y entero

    lower = np.zeros(n_vars)
    upper = np.full(n_vars, np.inf)

    constraints = []

    # R1: balance de camiones para todos los nodos, incluido CD
    rows, lb, ub = [], [], []
    for k in nodes:
        row = np.zeros(n_vars)
        for idx, (i, j) in enumerate(arcs):
            if j == k:
                row[idx] += 1
            if i == k:
                row[idx] -= 1
        rows.append(row)
        lb.append(0)
        ub.append(0)
    constraints.append(LinearConstraint(np.vstack(rows), np.array(lb), np.array(ub)))

    # R2: balance de pallets en clientes
    rows, lb, ub = [], [], []
    for k in nodes:
        row = np.zeros(n_vars)
        for idx, (i, j) in enumerate(arcs):
            f_idx = n_arcs + idx
            if j == k:
                row[f_idx] += 1
            if i == k:
                row[f_idx] -= 1
        if k == 0:
            # CD: entra - sale = -demanda total
            rhs = -sum(demand[i] for i in nodes if i != 0)
        else:
            rhs = demand[k]
        rows.append(row)
        lb.append(rhs)
        ub.append(rhs)
    constraints.append(LinearConstraint(np.vstack(rows), np.array(lb), np.array(ub)))

    # R4: f_ij <= capacity * y_ij
    rows, lb, ub = [], [], []
    for idx, _ in enumerate(arcs):
        row = np.zeros(n_vars)
        row[n_arcs + idx] = 1
        row[idx] = -capacity
        rows.append(row)
        lb.append(-np.inf)
        ub.append(0)
    constraints.append(LinearConstraint(np.vstack(rows), np.array(lb), np.array(ub)))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": gap},
    )

    if not res.success:
        return {
            "success": False,
            "message": res.message,
            "objective": None,
            "arcs": pd.DataFrame(),
            "demand": pd.DataFrame(),
        }

    y = res.x[:n_arcs]
    f = res.x[n_arcs:]

    rows = []
    for idx, (i, j) in enumerate(arcs):
        trucks = int(round(y[idx]))
        pallets = float(f[idx])
        if trucks > 0 or pallets > 1e-6:
            rows.append({
                "Desde nodo": i,
                "Desde": NODOS[i],
                "Hacia nodo": j,
                "Hacia": NODOS[j],
                "Distancia km": float(DIST_RAW[i, j]),
                "Camiones y(i,j)": trucks,
                "Pallets f(i,j)": round(pallets, 2),
                "Utilización %": round(100 * pallets / (capacity * trucks), 2) if trucks else 0,
                "Km ponderados": round(float(DIST_RAW[i, j]) * trucks, 2),
            })

    arcs_df = pd.DataFrame(rows).sort_values(["Desde nodo", "Hacia nodo"]).reset_index(drop=True)

    demand_df = pd.DataFrame({
        "Nodo": [i for i in nodes if i != 0],
        "Cantón": [NODOS[i] for i in nodes if i != 0],
        "Demanda pallets": [demand[i] for i in nodes if i != 0],
    })

    return {
        "success": True,
        "message": res.message,
        "objective": round(float(res.fun), 2),
        "arcs": arcs_df,
        "demand": demand_df,
        "total_demand": sum(demand[i] for i in nodes if i != 0),
        "capacity": capacity,
        "min_trucks": math.ceil(sum(demand[i] for i in nodes if i != 0) / capacity),
        "trucks_out": int(round(arcs_df.loc[arcs_df["Desde nodo"] == 0, "Camiones y(i,j)"].sum())) if not arcs_df.empty else 0,
        "trucks_in": int(round(arcs_df.loc[arcs_df["Hacia nodo"] == 0, "Camiones y(i,j)"].sum())) if not arcs_df.empty else 0,
    }


# ─────────────────────────────────────────────────────────────
# DATAFRAMES EDITABLES
# ─────────────────────────────────────────────────────────────

def base_demand_df():
    rows = []
    for i in range(1, 11):
        rows.append({
            "Nodo": i,
            "Cantón": NODOS[i],
            "Imperial": DEMANDA_PRODUCTO_BASE[i]["Imperial"],
            "Pilsen": DEMANDA_PRODUCTO_BASE[i]["Pilsen"],
            "Tropical": DEMANDA_PRODUCTO_BASE[i]["Tropical"],
            "Demanda total": DEMANDA_BASE[i],
        })
    return pd.DataFrame(rows)


def demand_dict_from_df(df: pd.DataFrame) -> Dict[int, float]:
    demand = {0: 0}
    for _, row in df.iterrows():
        demand[int(row["Nodo"])] = float(row["Demanda total"])
    return demand


def distance_df():
    return pd.DataFrame(DIST_RAW, index=[NODOS[i] for i in range(11)], columns=[NODOS[i] for i in range(11)])


# ─────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────

def tab_dashboard(result, demand_df, capacity):
    st.markdown(
        f"""
        <div class="hero">
            <h1>🚚 CVRP Heredia — Florida Bebidas</h1>
            <p>Modelo de distribución semanal con capacidad de camión y balance de flujo.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card(f"{result['total_demand']:.0f}", "Demanda total (pallets)", C3)
    with c2:
        card(f"{capacity:.0f}", "Capacidad por camión", C5)
    with c3:
        card(str(result["min_trucks"]), "Flota mínima teórica", C4)
    with c4:
        card("10", "Cantones atendidos", AZUL)

    section("Resultados del modelo")
    if result["success"]:
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            card(f"{result['objective']:.2f} km", "Distancia total óptima del modelo", C4)
        with r2:
            card(str(result["trucks_out"]), "Camiones que salen del CD", C3)
        with r3:
            card(str(result["trucks_in"]), "Camiones que regresan al CD", C5)
        with r4:
            card(f"{result['total_demand']:.0f}", "Pallets satisfechos", AZUL)
        st.success("El solver encontró una solución óptima o factible dentro de la tolerancia indicada.")
    else:
        st.error(f"No se encontró solución: {result['message']}")

    section("Demanda semanal por cantón")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(demand_df["Cantón"], demand_df["Demanda total"])
    ax.set_ylabel("Pallets")
    ax.set_xlabel("Cantón")
    ax.set_title("Demanda total por cantón")
    plt.xticks(rotation=35, ha="right")
    st.pyplot(fig)

    st.dataframe(demand_df, hide_index=True, use_container_width=True)


def tab_cantones(result, demand_df):
    section("Cantones y dataset")
    st.markdown(
        """
        <div class="note">
        Esta pantalla resume el <b>Hito 1: Demand & dataset</b>. Incluye lista de cantones,
        demanda semanal total, distribución por producto y cantón con mayor demanda.
        </div>
        """,
        unsafe_allow_html=True,
    )

    total = demand_df["Demanda total"].sum()
    mayor = demand_df.loc[demand_df["Demanda total"].idxmax()]
    menor = demand_df.loc[demand_df["Demanda total"].idxmin()]

    c1, c2, c3 = st.columns(3)
    with c1:
        card(f"{total:.0f}", "Demanda semanal total", C3)
    with c2:
        card(f"{mayor['Cantón']} ({mayor['Demanda total']:.0f})", "Cantón con mayor demanda", C4)
    with c3:
        card(f"{menor['Cantón']} ({menor['Demanda total']:.0f})", "Cantón con menor demanda", C5)

    section("Distribución por producto")
    prod_total = pd.DataFrame({
        "Producto": ["Imperial", "Pilsen", "Tropical"],
        "Pallets": [
            demand_df["Imperial"].sum(),
            demand_df["Pilsen"].sum(),
            demand_df["Tropical"].sum(),
        ],
    })

    ca, cb = st.columns([1, 1])
    with ca:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(prod_total["Producto"], prod_total["Pallets"])
        ax.set_title("Demanda por producto")
        ax.set_ylabel("Pallets")
        st.pyplot(fig)
    with cb:
        st.dataframe(prod_total, hide_index=True, use_container_width=True)

    section("Matriz de distancias por carretera")
    st.dataframe(distance_df(), use_container_width=True)

    st.info(
        "Nota: los valores cero fuera de la diagonal se mantienen porque vienen en la matriz original del archivo base del curso."
    )


def tab_camiones(result, capacity, velocidad, min_parada, min_pallet, jornada):
    section("Camiones y arcos seleccionados")
    st.markdown(
        """
        <div class="note">
        Esta pantalla corresponde al análisis de camiones. En este modelo, y(i,j) indica
        cuántos camiones pasan por cada arco i → j, y f(i,j) indica cuántos pallets pasan por ese arco.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not result["success"]:
        st.warning("No hay solución para mostrar.")
        return

    arcs_df = result["arcs"].copy()
    st.dataframe(arcs_df, hide_index=True, use_container_width=True)

    section("Distancia por arco utilizado")
    if not arcs_df.empty:
        plot_df = arcs_df.copy()
        plot_df["Arco"] = plot_df["Desde nodo"].astype(str) + "→" + plot_df["Hacia nodo"].astype(str)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(plot_df["Arco"], plot_df["Km ponderados"])
        ax.set_ylabel("Km ponderados")
        ax.set_title("Distancia ponderada por camiones")
        plt.xticks(rotation=35, ha="right")
        st.pyplot(fig)

    section("Parámetros de camiones físicos")
    st.markdown(
        f"""
        - Velocidad promedio: **{velocidad} km/h**  
        - Tiempo por parada: **{min_parada} min**  
        - Tiempo por pallet: **{min_pallet} min**  
        - Jornada máxima: **{jornada} min**  
        """
    )

    st.warning(
        "El modelo MILP optimiza arcos y flujo de carga. La asignación final de trips a camiones físicos puede agregarse como una etapa posterior tipo bin-packing si el profesor lo solicita."
    )



def tab_red_optima(result):
    section("Visualización de la red óptima")
    st.markdown(
        """
        <div class="note">
        Esta visualización muestra los arcos que fueron seleccionados por el modelo MILP.
        El grosor de cada línea aumenta cuando pasan más camiones por ese arco.
        Al pasar el cursor sobre una línea se observan camiones, pallets y distancia.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not result["success"]:
        st.warning("No hay solución para visualizar.")
        return

    arcs_df = result["arcs"].copy()
    if arcs_df.empty:
        st.warning("La solución no contiene arcos seleccionados.")
        return

    fig = go.Figure()

    for _, row in arcs_df.iterrows():
        i = int(row["Desde nodo"])
        j = int(row["Hacia nodo"])
        x0, y0 = POSICIONES[i]
        x1, y1 = POSICIONES[j]
        trucks = int(row["Camiones y(i,j)"])
        pallets = row["Pallets f(i,j)"]
        dist_km = row["Distancia km"]

        hover = (
            f"<b>{row['Desde']} → {row['Hacia']}</b><br>"
            f"Arco: {i} → {j}<br>"
            f"Camiones: {trucks}<br>"
            f"Pallets: {pallets}<br>"
            f"Distancia: {dist_km} km<br>"
            f"Km ponderados: {row['Km ponderados']} km"
        )

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=max(1.5, min(8, 1.4 * trucks)), color="rgba(31,55,99,0.55)"),
                hoverinfo="text",
                text=hover,
                showlegend=False,
            )
        )

    node_x = []
    node_y = []
    node_text = []
    node_labels = []
    node_sizes = []
    for i, name in NODOS.items():
        x, y = POSICIONES[i]
        node_x.append(x)
        node_y.append(y)
        node_labels.append(str(i))
        demand_value = DEMANDA_BASE.get(i, 0)
        node_sizes.append(26 if i == 0 else 16 + demand_value / 7)
        node_text.append(f"<b>Nodo {i}: {name}</b><br>Demanda base: {demand_value} pallets")

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="middle center",
            marker=dict(
                size=node_sizes,
                color=["#C93638" if i == 0 else "#62C4DA" for i in NODOS],
                line=dict(width=2, color="white"),
            ),
            hovertext=node_text,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title="Red de distribución óptima según el modelo MILP",
        height=600,
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )

    st.plotly_chart(fig, use_container_width=True)

    section("Tabla de arcos utilizados")
    tabla = arcs_df[[
        "Desde nodo", "Desde", "Hacia nodo", "Hacia",
        "Camiones y(i,j)", "Pallets f(i,j)", "Distancia km",
        "Km ponderados", "Utilización %"
    ]].copy()
    st.dataframe(tabla, hide_index=True, use_container_width=True)

    csv = tabla.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Descargar arcos óptimos en CSV",
        csv,
        "arcos_optimos_heredia.csv",
        "text/csv",
    )

    st.info(
        "Nota: las posiciones de los nodos son aproximadas para visualizar la red. "
        "El modelo utiliza exclusivamente la matriz de distancias del caso."
    )


def tab_modelo():
    section("Modelo matemático AMPL")
    st.markdown(
        """
        El modelo sigue la estructura solicitada: variables de camiones, variables de carga,
        función objetivo de distancia y restricciones de balance, demanda y capacidad.
        """
    )

    with st.expander("Variables de decisión", expanded=True):
        st.markdown(
            """
            | Variable | Tipo | Significado |
            |---|---|---|
            | y(i,j) | Entera ≥ 0 | Cantidad de camiones que viajan del nodo i al nodo j |
            | f(i,j) | Continua ≥ 0 | Cantidad de pallets transportados del nodo i al nodo j |
            """
        )

    with st.expander("Función objetivo", expanded=True):
        st.latex(r"\min Z = \sum_{(i,j)\in A} dist_{ij}\cdot y_{ij}")
        st.markdown("Se minimiza la distancia total recorrida por los camiones.")

    with st.expander("Restricciones", expanded=True):
        st.markdown("**R1. Balance de camiones:**")
        st.latex(r"\sum_{(i,k)\in A} y_{ik} - \sum_{(k,j)\in A} y_{kj}=0")
        st.markdown("**R2. Balance de carga:**")
        st.latex(r"\sum_{(i,k)\in A} f_{ik} - \sum_{(k,j)\in A} f_{kj}=d_k")
        st.markdown("**R3. Carga total despachada desde CD:**")
        st.latex(r"\sum_{(0,j)\in A} f_{0j}=D")
        st.markdown("**R4. Capacidad / Gran M:**")
        st.latex(r"f_{ij}\leq 24y_{ij}")

    with st.expander("Código AMPL (.mod)"):
        st.code(AMPL_MOD, language="text")


def tab_optimo(result, demand_df, capacity):
    section("Óptimo del modelo")
    if not result["success"]:
        st.error("No se puede interpretar optimalidad porque el solver no encontró solución.")
        return

    st.markdown(
        f"""
        <div class="note">
        La solución se considera óptima para el modelo implementado porque el solver MILP minimiza
        la función objetivo respetando simultáneamente las restricciones de balance de camiones,
        balance de pallets y capacidad por camión.
        </div>
        """,
        unsafe_allow_html=True,
    )

    total = result["total_demand"]
    min_trucks = result["min_trucks"]

    st.markdown(f"""
    ### Interpretación

    - Se minimizó la distancia total recorrida.
    - Se satisfizo la demanda completa de **{total:.0f} pallets**.
    - Se respetó la capacidad de **{capacity:.0f} pallets por camión**.
    - Se utilizaron **{result["trucks_out"]} camiones saliendo del CD**.
    - La flota mínima teórica es **⌈{total:.0f}/{capacity:.0f}⌉ = {min_trucks} camiones**.
    - Se cumplieron las restricciones de flujo, demanda, capacidad, no negatividad e integralidad.
    - Por lo tanto, cualquier otra solución factible del modelo tendría una distancia igual o mayor a **{result['objective']:.2f} km**.
    """)

    section("Prompt para explicar rutas de nodos")
    prompt = f"""
Explique la solución de distribución para Florida Bebidas en Heredia usando la notación de nodos.
Considere que el nodo 0 es el CD Heredia y los nodos 1 al 10 son los cantones:
1 Heredia, 2 Barva, 3 Santo Domingo, 4 Santa Bárbara, 5 San Rafael,
6 San Isidro, 7 Belén, 8 Flores, 9 San Pablo y 10 Sarapiquí.

Use la tabla de arcos seleccionados para explicar:
1. Qué arcos fueron utilizados.
2. Cuántos camiones y pallets pasan por cada arco.
3. Cómo se satisface la demanda de 359 pallets.
4. Por qué se respeta la capacidad de {capacity:.0f} pallets por camión.
5. Por qué la distancia total obtenida es {result['objective']:.2f} km.
"""
    st.code(prompt, language="text")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    inject_css()

    st.sidebar.markdown("## 🚚 Florida Bebidas")
    st.sidebar.markdown("**Provincia fija:** Heredia")
    st.sidebar.divider()

    st.sidebar.markdown("### Parámetros editables")
    capacity = st.sidebar.number_input("Capacidad por camión (pallets)", min_value=1.0, max_value=100.0, value=24.0, step=1.0)
    velocidad = st.sidebar.number_input("Velocidad promedio (km/h)", min_value=1, max_value=120, value=40, step=1)
    min_parada = st.sidebar.number_input("Minutos por parada", min_value=0, max_value=120, value=15, step=1)
    min_pallet = st.sidebar.number_input("Minutos por pallet", min_value=0, max_value=30, value=3, step=1)
    jornada = st.sidebar.number_input("Jornada máxima (min)", min_value=60, max_value=1000, value=480, step=10)

    st.sidebar.divider()
    time_limit = st.sidebar.slider("Tiempo máximo del solver (s)", 10, 300, 120, 10)
    gap = st.sidebar.select_slider("Tolerancia MIP gap", options=[0.0, 0.001, 0.005, 0.01], value=0.0)

    st.sidebar.info("Al cambiar datos o parámetros, la app vuelve a resolver el modelo.")

    if "demand_df" not in st.session_state:
        st.session_state.demand_df = base_demand_df()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Dashboard",
        "🏙️ Cantones",
        "🚛 Camiones",
        "🕸️ Red Óptima",
        "📐 Modelo AMPL",
        "🏆 Óptimo",
    ])

    with tab2:
        section("Editor de demanda")
        st.markdown("Puedes modificar la demanda total para probar escenarios. Luego la app resuelve nuevamente.")
        edited_df = st.data_editor(
            st.session_state.demand_df,
            use_container_width=True,
            hide_index=True,
            disabled=["Nodo", "Cantón"],
            column_config={
                "Demanda total": st.column_config.NumberColumn(min_value=0, step=1),
                "Imperial": st.column_config.NumberColumn(min_value=0, step=1),
                "Pilsen": st.column_config.NumberColumn(min_value=0, step=1),
                "Tropical": st.column_config.NumberColumn(min_value=0, step=1),
            },
            key="editor_demanda",
        )
        st.session_state.demand_df = edited_df

    demand_df = st.session_state.demand_df.copy()
    demand = demand_dict_from_df(demand_df)

    with st.spinner("Resolviendo modelo MILP con los datos actuales..."):
        result = solve_milp(demand=demand, capacity=capacity, time_limit=time_limit, gap=gap)

    with tab1:
        tab_dashboard(result, demand_df, capacity)

    with tab2:
        tab_cantones(result, demand_df)

    with tab3:
        tab_camiones(result, capacity, velocidad, min_parada, min_pallet, jornada)

    with tab4:
        tab_red_optima(result)

    with tab5:
        tab_modelo()

    with tab6:
        tab_optimo(result, demand_df, capacity)


if __name__ == "__main__":
    main()
