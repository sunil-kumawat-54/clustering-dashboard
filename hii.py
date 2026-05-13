# ============================================================
# requirements.txt (install before running):
# streamlit>=1.32.0
# scikit-learn>=1.4.0
# numpy>=1.26.0
# pandas>=2.2.0
# plotly>=5.20.0
# matplotlib>=3.8.0
# seaborn>=0.13.0
# scipy>=1.12.0
# kaggle>=1.6.0  (optional – falls back to synthetic data)
# ============================================================
# Run: streamlit run app.py
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from sklearn.cluster import (
    KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.datasets import (
    make_blobs,
    make_moons,
    make_circles,
    make_classification,
)

# ─── PAGE CONFIG ────────────────────────────────────────────
st.set_page_config(
    page_title="⚡ ActivCluster — Activation × Clustering",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── GLOBAL CSS ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* ── background ── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0f1629 40%, #0a1520 100%);
    color: #e2e8f0;
}

/* ── sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b2e 100%);
    border-right: 1px solid #1e2d4a;
}

/* ── metric cards ── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #111827, #1a2540);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 14px;
    box-shadow: 0 4px 20px rgba(0,200,255,0.08);
}

/* ── headings ── */
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #111827;
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #64748b;
    font-weight: 600;
    border-radius: 8px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #0ea5e9, #6366f1) !important;
    color: white !important;
}

/* ── selectbox / slider ── */
.stSelectbox > div > div,
.stSlider > div { color: #94a3b8; }

/* ── expander ── */
.streamlit-expanderHeader {
    background: #111827 !important;
    border: 1px solid #1e3a5f !important;
    border-radius: 8px !important;
    color: #38bdf8 !important;
    font-weight: 600 !important;
}

/* ── glowing pill badge ── */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.05em;
}
.badge-cyan  { background: #0ea5e920; color: #38bdf8; border: 1px solid #0ea5e9; }
.badge-purple{ background: #6366f120; color: #a5b4fc; border: 1px solid #6366f1; }
.badge-green { background: #10b98120; color: #6ee7b7; border: 1px solid #10b981; }
.badge-amber { background: #f59e0b20; color: #fcd34d; border: 1px solid #f59e0b; }
.badge-pink  { background: #ec489920; color: #f9a8d4; border: 1px solid #ec4899; }

/* ── info panel ── */
.info-panel {
    background: linear-gradient(135deg, #111827, #1a2540);
    border-left: 4px solid #0ea5e9;
    border-radius: 0 10px 10px 0;
    padding: 16px 20px;
    margin: 10px 0;
    font-size: 0.9rem;
    line-height: 1.7;
}

/* ── section divider ── */
.divider {
    border: none;
    border-top: 1px solid #1e3a5f;
    margin: 20px 0;
}

/* ── formula box ── */
.formula-box {
    background: #0d1117;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 12px 18px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: #f9a8d4;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  ACTIVATION FUNCTIONS
# ════════════════════════════════════════════════════════════

ACTIVATION_META = {
    "None (Raw)": {
        "fn":      lambda x: x,
        "formula": "f(x) = x",
        "color":   "#94a3b8",
        "badge":   "badge-cyan",
        "insight": "Baseline — data is clustered as-is after standard scaling.",
        "usecase": "Works well when features already have well-separated Gaussian distributions.",
    },
    "ReLU": {
        "fn":      lambda x: np.maximum(0, x),
        "formula": "f(x) = max(0, x)",
        "color":   "#38bdf8",
        "badge":   "badge-cyan",
        "insight": "Zeroes out negative values → clusters in positive quadrant only. "
                   "Creates sparse, angular cluster boundaries. Great for non-negative sensor data.",
        "usecase": "Anomaly detection, sensor/IoT clustering, image pixel segmentation.",
    },
    "Sigmoid": {
        "fn":      lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500))),
        "formula": "f(x) = 1 / (1 + e^{-x})",
        "color":   "#a5b4fc",
        "badge":   "badge-purple",
        "insight": "Squashes all values to (0,1). Reduces outlier influence dramatically. "
                   "Clusters compress toward center — ideal when extreme values distort geometry.",
        "usecase": "Customer segmentation with skewed spend data, medical risk stratification.",
    },
    "Tanh": {
        "fn":      lambda x: np.tanh(x),
        "formula": "f(x) = tanh(x) = (e^x - e^{-x}) / (e^x + e^{-x})",
        "color":   "#6ee7b7",
        "badge":   "badge-green",
        "insight": "Symmetric version of Sigmoid → output in (-1, 1). Preserves sign information. "
                   "Better gradient behavior and cluster symmetry than Sigmoid.",
        "usecase": "Biometric clustering, sentiment-feature clustering, time-series pattern grouping.",
    },
    "Leaky ReLU": {
        "fn":      lambda x: np.where(x > 0, x, 0.01 * x),
        "formula": "f(x) = x if x>0 else 0.01x",
        "color":   "#fcd34d",
        "badge":   "badge-amber",
        "insight": "Solves the 'dying neuron' problem of ReLU — negative values aren't killed, "
                   "just shrunk. Retains more structural information in negative regions.",
        "usecase": "Financial transaction clustering where negative deltas matter.",
    },
    "ELU": {
        "fn":      lambda x: np.where(x > 0, x, np.exp(np.clip(x, -500, 0)) - 1),
        "formula": "f(x) = x if x>0 else α(e^x - 1), α=1",
        "color":   "#f9a8d4",
        "badge":   "badge-pink",
        "insight": "Smooth negative saturation → pushes mean activations closer to zero. "
                   "Creates rounder, more spherical cluster boundaries.",
        "usecase": "NLP embedding clustering, deep-feature latent space clustering.",
    },
    "Softmax (col-wise)": {
        "fn":      lambda x: np.exp(x - x.max(axis=0)) / np.exp(x - x.max(axis=0)).sum(axis=0),
        "formula": "f(xᵢ) = e^{xᵢ} / Σ e^{xⱼ}",
        "color":   "#fb923c",
        "badge":   "badge-amber",
        "insight": "Converts feature columns into probability distributions (sum to 1). "
                   "Extreme values dominate — cluster boundaries become very sharp.",
        "usecase": "Multi-class feature probability clustering, topic modeling grouping.",
    },
    "GELU": {
        "fn":      lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))),
        "formula": "f(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))",
        "color":   "#c084fc",
        "badge":   "badge-purple",
        "insight": "Smooth, probabilistic gating — used in Transformers/BERT. "
                   "Creates naturally smooth, curved cluster separation boundaries.",
        "usecase": "Text embedding clustering, LLM-derived feature clustering.",
    },
}

CLUSTER_ALGORITHMS = {
    "K-Means":              lambda k, **kw: KMeans(n_clusters=k, random_state=42, n_init=10),
    "Agglomerative":        lambda k, **kw: AgglomerativeClustering(n_clusters=k),
    "DBSCAN":               lambda k, **kw: DBSCAN(eps=kw.get("eps", 0.5), min_samples=kw.get("min_samples", 5)),
    "Spectral Clustering":  lambda k, **kw: SpectralClustering(n_clusters=k, random_state=42, affinity="nearest_neighbors"),
}

DATASET_INFO = {
    "Blobs (Easy)":         "Isotropic Gaussian clusters — the classic benchmark.",
    "Moons (Non-linear)":   "Two interleaving half-circles — tests non-linear separation.",
    "Circles (Nested)":     "Concentric circles — challenges distance-based methods.",
    "Anisotropic Blobs":    "Stretched blobs — cluster shapes are elongated ellipses.",
    "High-Dim (PCA shown)": "8-feature synthetic classification data reduced to 2D via PCA.",
    "Mall Customers":       "Synthetic mall customer data (Age, Income, Spending Score).",
    "Credit Risk":          "Synthetic credit risk features for customer segmentation.",
}


# ════════════════════════════════════════════════════════════
#  DATA LOADERS
# ════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_dataset(name: str, n_samples: int = 400):
    rng = np.random.default_rng(42)

    if name == "Blobs (Easy)":
        X, y = make_blobs(n_samples=n_samples, centers=4, cluster_std=1.0, random_state=42)
        return pd.DataFrame(X, columns=["Feature_1", "Feature_2"]), y

    elif name == "Moons (Non-linear)":
        X, y = make_moons(n_samples=n_samples, noise=0.08, random_state=42)
        return pd.DataFrame(X, columns=["Feature_1", "Feature_2"]), y

    elif name == "Circles (Nested)":
        X, y = make_circles(n_samples=n_samples, noise=0.05, factor=0.5, random_state=42)
        return pd.DataFrame(X, columns=["Feature_1", "Feature_2"]), y

    elif name == "Anisotropic Blobs":
        X, y = make_blobs(n_samples=n_samples, centers=3, random_state=42)
        T = np.array([[0.6, -0.6], [-0.4, 0.8]])
        X = X @ T
        return pd.DataFrame(X, columns=["Feature_1", "Feature_2"]), y

    elif name == "High-Dim (PCA shown)":
        X, y = make_classification(
            n_samples=n_samples, n_features=8, n_informative=4,
            n_clusters_per_class=1, random_state=42
        )
        pca = PCA(n_components=2)
        X2 = pca.fit_transform(X)
        return pd.DataFrame(X2, columns=["PC1", "PC2"]), y

    elif name == "Mall Customers":
        age     = rng.integers(18, 70, n_samples)
        income  = rng.normal(55, 25, n_samples).clip(10, 140)
        score   = rng.normal(50, 25, n_samples).clip(1, 100)
        X = np.column_stack([age, income, score])
        # PCA → 2D for visualisation
        scaler = StandardScaler()
        X2 = PCA(n_components=2).fit_transform(scaler.fit_transform(X))
        return pd.DataFrame(X2, columns=["PCA-1 (Age/Income)", "PCA-2 (Spending)"]), None

    elif name == "Credit Risk":
        credit_score  = rng.normal(650, 100, n_samples).clip(300, 850)
        debt_ratio    = rng.beta(2, 5, n_samples)
        monthly_income= rng.lognormal(8.5, 0.6, n_samples)
        num_loans     = rng.integers(0, 10, n_samples)
        X = np.column_stack([credit_score, debt_ratio, monthly_income, num_loans])
        scaler = StandardScaler()
        X2 = PCA(n_components=2).fit_transform(scaler.fit_transform(X))
        return pd.DataFrame(X2, columns=["PCA-1 (Credit)", "PCA-2 (Debt/Loans)"]), None

    else:
        X, y = make_blobs(n_samples=n_samples, centers=3, random_state=0)
        return pd.DataFrame(X, columns=["Feature_1", "Feature_2"]), y


# ════════════════════════════════════════════════════════════
#  CORE PIPELINE
# ════════════════════════════════════════════════════════════

def apply_activation(X: np.ndarray, name: str) -> np.ndarray:
    fn = ACTIVATION_META[name]["fn"]
    return fn(X)


def run_clustering(X: np.ndarray, algorithm: str, k: int, eps: float, min_samples: int):
    algo = CLUSTER_ALGORITHMS[algorithm](k, eps=eps, min_samples=min_samples)
    labels = algo.fit_predict(X)
    return labels


def compute_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    unique = np.unique(labels[labels >= 0])
    if len(unique) < 2:
        return {"Silhouette": None, "Davies-Bouldin": None, "Calinski-Harabasz": None}
    mask = labels >= 0
    X_clean, l_clean = X[mask], labels[mask]
    if len(np.unique(l_clean)) < 2:
        return {"Silhouette": None, "Davies-Bouldin": None, "Calinski-Harabasz": None}
    try:
        return {
            "Silhouette":        round(silhouette_score(X_clean, l_clean), 4),
            "Davies-Bouldin":    round(davies_bouldin_score(X_clean, l_clean), 4),
            "Calinski-Harabasz": round(calinski_harabasz_score(X_clean, l_clean), 2),
        }
    except Exception:
        return {"Silhouette": None, "Davies-Bouldin": None, "Calinski-Harabasz": None}


# ════════════════════════════════════════════════════════════
#  PLOTTING HELPERS
# ════════════════════════════════════════════════════════════

PALETTE = px.colors.qualitative.Bold + px.colors.qualitative.Vivid

def scatter_cluster_fig(X: np.ndarray, labels: np.ndarray,
                        title: str, x_col: str, y_col: str,
                        activation_color: str = "#38bdf8") -> go.Figure:
    df = pd.DataFrame({x_col: X[:, 0], y_col: X[:, 1], "Cluster": labels.astype(str)})
    noise = df["Cluster"] == "-1"

    fig = go.Figure()

    for i, cl in enumerate(sorted(df["Cluster"].unique())):
        mask = df["Cluster"] == cl
        label_name = "Noise" if cl == "-1" else f"Cluster {cl}"
        color = "#4b5563" if cl == "-1" else PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=df.loc[mask, x_col], y=df.loc[mask, y_col],
            mode="markers",
            name=label_name,
            marker=dict(color=color, size=6, opacity=0.8,
                        line=dict(width=0.5, color="#0a0e1a")),
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#e2e8f0")),
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(color="#94a3b8", family="Space Grotesk"),
        xaxis=dict(showgrid=True, gridcolor="#1e2d4a", zeroline=False, title=x_col),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4a", zeroline=False, title=y_col),
        legend=dict(bgcolor="#0d1117", bordercolor="#1e3a5f", borderwidth=1),
        margin=dict(l=40, r=20, t=50, b=40),
        height=380,
    )
    return fig


def activation_curve_fig(name: str) -> go.Figure:
    x = np.linspace(-4, 4, 300)
    fn = ACTIVATION_META[name]["fn"]
    try:
        y = fn(x.reshape(-1, 1)).ravel()
    except Exception:
        y = fn(x)

    color = ACTIVATION_META[name]["color"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines",
        line=dict(color=color, width=3),
        fill="tozeroy",
        fillcolor=color.replace(")", ", 0.10)").replace("rgb", "rgba") if "rgb" in color else color + "18",
        name=name,
    ))
    fig.add_hline(y=0, line=dict(color="#1e3a5f", dash="dot"))
    fig.add_vline(x=0, line=dict(color="#1e3a5f", dash="dot"))
    fig.update_layout(
        title=dict(text=f"f(x) — {name}", font=dict(size=13, color="#e2e8f0")),
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(color="#94a3b8", family="Space Grotesk"),
        xaxis=dict(showgrid=True, gridcolor="#1e2d4a", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4a", zeroline=False),
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
        height=280,
    )
    return fig


def metrics_delta_fig(raw_m: dict, act_m: dict) -> go.Figure:
    metrics = ["Silhouette", "Calinski-Harabasz"]
    raw_vals = [raw_m.get(m) or 0 for m in metrics]
    act_vals = [act_m.get(m) or 0 for m in metrics]

    fig = go.Figure(data=[
        go.Bar(name="Raw Data",  x=metrics, y=raw_vals, marker_color="#1e3a5f",
               text=[f"{v:.3f}" for v in raw_vals], textposition="outside"),
        go.Bar(name="Activated", x=metrics, y=act_vals, marker_color="#0ea5e9",
               text=[f"{v:.3f}" for v in act_vals], textposition="outside"),
    ])
    fig.update_layout(
        barmode="group",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(color="#94a3b8", family="Space Grotesk"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#1e2d4a", zeroline=False),
        legend=dict(bgcolor="#0d1117", bordercolor="#1e3a5f"),
        margin=dict(l=40, r=20, t=30, b=40),
        height=260,
        title=dict(text="Metric Comparison: Raw vs Activated", font=dict(color="#e2e8f0", size=13)),
    )
    return fig


def distribution_fig(X_raw: np.ndarray, X_act: np.ndarray, name: str) -> go.Figure:
    color = ACTIVATION_META[name]["color"]
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Feature 1 Distribution", "Feature 2 Distribution"])
    for col_idx in range(2):
        fig.add_trace(go.Histogram(
            x=X_raw[:, col_idx], name="Raw", opacity=0.6,
            marker_color="#1e3a5f", nbinsx=30,
            showlegend=(col_idx == 0),
        ), row=1, col=col_idx + 1)
        fig.add_trace(go.Histogram(
            x=X_act[:, col_idx], name=name, opacity=0.7,
            marker_color=color, nbinsx=30,
            showlegend=(col_idx == 0),
        ), row=1, col=col_idx + 1)
    fig.update_layout(
        barmode="overlay",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#111827",
        font=dict(color="#94a3b8", family="Space Grotesk"),
        legend=dict(bgcolor="#0d1117", bordercolor="#1e3a5f"),
        margin=dict(l=40, r=20, t=50, b=40),
        height=260,
        title=dict(text="Feature Distribution: Raw vs Activated", font=dict(color="#e2e8f0", size=13)),
    )
    for axis in fig.layout:
        if "xaxis" in axis or "yaxis" in axis:
            fig.layout[axis].update(showgrid=True, gridcolor="#1e2d4a")
    return fig


# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚡ ActivCluster")
    st.markdown(
        '<p style="color:#64748b;font-size:0.8rem;margin-top:-10px;">Activation × Clustering Explorer</p>',
        unsafe_allow_html=True,
    )
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Dataset
    st.markdown("### 📦 Dataset")
    dataset_name = st.selectbox("Choose dataset", list(DATASET_INFO.keys()), index=0)
    n_samples = st.slider("Sample size", 150, 800, 350, step=50)
    st.markdown(
        f'<div class="info-panel">{DATASET_INFO[dataset_name]}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Activation
    st.markdown("### ⚡ Activation Function")
    activation_name = st.selectbox("Select activation", list(ACTIVATION_META.keys()), index=1)
    meta = ACTIVATION_META[activation_name]
    st.markdown(
        f'<div class="formula-box">{meta["formula"]}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Algorithm
    st.markdown("### 🔬 Clustering Algorithm")
    algo_name = st.selectbox("Algorithm", list(CLUSTER_ALGORITHMS.keys()), index=0)
    k = st.slider("Number of clusters (k)", 2, 8, 3)

    eps, min_samples = 0.5, 5
    if algo_name == "DBSCAN":
        eps         = st.slider("DBSCAN ε (eps)", 0.1, 2.0, 0.5, 0.05)
        min_samples = st.slider("DBSCAN min_samples", 2, 20, 5)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Preprocessing
    st.markdown("### ⚙️ Preprocessing")
    scaler_choice = st.radio("Scale before activation?", ["StandardScaler", "MinMaxScaler", "None"])

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown(
        '<p style="color:#334155;font-size:0.72rem;text-align:center;">'
        'Built with Streamlit · scikit-learn · Plotly</p>',
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════
#  MAIN HEADER
# ════════════════════════════════════════════════════════════

st.markdown("""
<div style="text-align:center;padding:20px 0 8px 0;">
  <h1 style="font-size:2.4rem;font-weight:700;
     background:linear-gradient(90deg,#38bdf8,#a5b4fc,#6ee7b7);
     -webkit-background-clip:text;-webkit-text-fill-color:transparent;
     margin-bottom:4px;">
    ⚡ ActivCluster Dashboard
  </h1>
  <p style="color:#64748b;font-size:1rem;margin:0;">
    Visualise how Activation Functions reshape Feature Space &amp; impact Clustering quality
  </p>
</div>
""", unsafe_allow_html=True)

# ── active badges
badge_cls = meta["badge"]
st.markdown(
    f'<div style="text-align:center;margin-bottom:16px;">'
    f'<span class="badge {badge_cls}">{activation_name}</span> &nbsp;'
    f'<span class="badge badge-cyan">{algo_name}</span> &nbsp;'
    f'<span class="badge badge-green">{dataset_name}</span> &nbsp;'
    f'<span class="badge badge-amber">k = {k}</span>'
    f'</div>',
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════
#  PIPELINE EXECUTION
# ════════════════════════════════════════════════════════════

with st.spinner("⚡ Running pipeline…"):
    df_raw, true_labels = load_dataset(dataset_name, n_samples)
    X_raw = df_raw.values.astype(float)
    feat_names = df_raw.columns.tolist()

    # Scaling
    if scaler_choice == "StandardScaler":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
    elif scaler_choice == "MinMaxScaler":
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_raw)
    else:
        X_scaled = X_raw.copy()

    # Activation
    X_act = apply_activation(X_scaled, activation_name)
    X_act = np.nan_to_num(X_act, nan=0.0, posinf=5.0, neginf=-5.0)

    # Clustering
    labels_raw = run_clustering(X_scaled, algo_name, k, eps, min_samples)
    labels_act = run_clustering(X_act,    algo_name, k, eps, min_samples)

    # Metrics
    metrics_raw = compute_metrics(X_scaled, labels_raw)
    metrics_act = compute_metrics(X_act,    labels_act)


# ════════════════════════════════════════════════════════════
#  TOP KPI STRIP
# ════════════════════════════════════════════════════════════

c1, c2, c3, c4, c5 = st.columns(5)

def delta_str(key, better_high=True):
    r, a = metrics_raw.get(key), metrics_act.get(key)
    if r is None or a is None:
        return None, None
    d = a - r
    if not better_high:
        d = -d
    return a, d

sil_val, sil_d   = delta_str("Silhouette",        True)
db_val,  db_d    = delta_str("Davies-Bouldin",     False)
ch_val,  ch_d    = delta_str("Calinski-Harabasz",  True)

c1.metric("Activation",       activation_name)
c2.metric("Algorithm",        algo_name)
c3.metric("Silhouette ↑",     f"{sil_val:.4f}" if sil_val else "N/A", f"{sil_d:+.4f}" if sil_d else None)
c4.metric("Davies-Bouldin ↓", f"{db_val:.4f}"  if db_val  else "N/A", f"{db_d:+.4f}"  if db_d  else None)
c5.metric("Calinski-H ↑",     f"{ch_val:.2f}"  if ch_val  else "N/A", f"{ch_d:+.2f}"  if ch_d  else None)


st.markdown('<hr class="divider">', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
#  TABS
# ════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️  Cluster Comparison",
    "📊  Metrics & Distributions",
    "⚡  Activation Deep-Dive",
    "📚  All Activations Guide",
])


# ─── TAB 1: Cluster Comparison ──────────────────────────────
with tab1:
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown(
            f'<p style="text-align:center;color:#94a3b8;font-size:0.85rem;">'
            f'Raw (Scaled) — {scaler_choice}</p>',
            unsafe_allow_html=True,
        )
        fig_raw = scatter_cluster_fig(
            X_scaled, labels_raw,
            f"Raw Data · {algo_name} (k={k})",
            feat_names[0], feat_names[1],
        )
        st.plotly_chart(fig_raw, use_container_width=True)

    with col_r:
        st.markdown(
            f'<p style="text-align:center;color:{meta["color"]};font-size:0.85rem;">'
            f'After {activation_name} Activation</p>',
            unsafe_allow_html=True,
        )
        fig_act = scatter_cluster_fig(
            X_act, labels_act,
            f"{activation_name} → {algo_name} (k={k})",
            feat_names[0], feat_names[1],
            meta["color"],
        )
        st.plotly_chart(fig_act, use_container_width=True)

    # Anti-gravity insight
    st.markdown(
        f'<div class="info-panel">'
        f'<strong style="color:{meta["color"]};">🔭 Anti-Gravity Effect — {activation_name}</strong><br>'
        f'{meta["insight"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Show true labels if available
    if true_labels is not None:
        with st.expander("🏷️ Show Ground-Truth Labels"):
            fig_true = scatter_cluster_fig(
                X_scaled, true_labels,
                "Ground-Truth Labels",
                feat_names[0], feat_names[1],
            )
            st.plotly_chart(fig_true, use_container_width=True)


# ─── TAB 2: Metrics & Distributions ────────────────────────
with tab2:
    col_m, col_d = st.columns([1, 1.4])

    with col_m:
        # Metrics table
        rows = []
        for m_name in ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]:
            r_val = metrics_raw.get(m_name)
            a_val = metrics_act.get(m_name)
            better_high = m_name != "Davies-Bouldin"
            if r_val is not None and a_val is not None:
                delta  = a_val - r_val
                winner = "✅ Activated" if (delta > 0) == better_high else "⬅️ Raw"
            else:
                delta, winner = None, "N/A"
            rows.append({
                "Metric":    m_name,
                "Raw":       f"{r_val:.4f}" if r_val is not None else "—",
                "Activated": f"{a_val:.4f}" if a_val is not None else "—",
                "Δ":         f"{delta:+.4f}" if delta is not None else "—",
                "Winner":    winner,
            })
        df_metrics = pd.DataFrame(rows)
        st.markdown("#### 📋 Metric Scorecard")
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

        st.markdown("#### 📈 Score Comparison")
        st.plotly_chart(metrics_delta_fig(metrics_raw, metrics_act), use_container_width=True)

    with col_d:
        st.markdown("#### 🌊 Feature Distributions")
        st.plotly_chart(distribution_fig(X_scaled, X_act, activation_name), use_container_width=True)

        # Cluster sizes
        st.markdown("#### 🔢 Cluster Size Breakdown")
        size_col1, size_col2 = st.columns(2)
        for col_w, labels, title in [
            (size_col1, labels_raw, "Raw"),
            (size_col2, labels_act, "Activated"),
        ]:
            unique, counts = np.unique(labels, return_counts=True)
            df_sz = pd.DataFrame({"Cluster": unique.astype(str), "Size": counts})
            fig_sz = px.bar(
                df_sz, x="Cluster", y="Size",
                color="Cluster",
                color_discrete_sequence=PALETTE,
                title=f"{title} Cluster Sizes",
            )
            fig_sz.update_layout(
                paper_bgcolor="#0d1117", plot_bgcolor="#111827",
                font=dict(color="#94a3b8"), showlegend=False,
                margin=dict(l=20, r=10, t=40, b=30), height=220,
            )
            col_w.plotly_chart(fig_sz, use_container_width=True)


# ─── TAB 3: Activation Deep-Dive ────────────────────────────
with tab3:
    col_curve, col_info = st.columns([1, 1.2])

    with col_curve:
        st.markdown(f"#### ⚡ {activation_name} — Curve")
        st.plotly_chart(activation_curve_fig(activation_name), use_container_width=True)

        st.markdown("**Formula:**")
        st.latex(
            meta["formula"]
            .replace("f(x) = ", "")
            .replace("f(xᵢ) = ", "")
            .replace("≈ ", "")
        )

    with col_info:
        st.markdown("#### 🔭 Insight & Use Case")
        st.markdown(
            f'<div class="info-panel">'
            f'<strong style="color:{meta["color"]};">Why use {activation_name} before clustering?</strong><br><br>'
            f'{meta["insight"]}<br><br>'
            f'<strong style="color:#6ee7b7;">🏭 Real-World Use Case:</strong><br>'
            f'{meta["usecase"]}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("#### 🛡️ Anti-Gravity Concept")
        st.markdown(
            '<div class="info-panel">'
            'Activation functions act as <strong style="color:#38bdf8;">gravitational field inverters</strong> '
            'on your data manifold. They distort the metric space in which clustering operates — '
            'pulling certain regions together and <em>pushing others apart</em>. '
            'This "anti-gravity" effect can reveal hidden cluster structure that Euclidean-distance '
            'methods cannot find in raw feature space.'
            '</div>',
            unsafe_allow_html=True,
        )

        # Compare all activations numerically
        st.markdown("#### 📊 All Activations vs Raw — Silhouette")
        sil_rows = []
        for act_n, act_meta in ACTIVATION_META.items():
            try:
                X_tmp = act_meta["fn"](X_scaled)
                X_tmp = np.nan_to_num(X_tmp, nan=0.0, posinf=5.0, neginf=-5.0)
                lbl   = run_clustering(X_tmp, algo_name, k, eps, min_samples)
                m     = compute_metrics(X_tmp, lbl)
                sil_rows.append({"Activation": act_n, "Silhouette": m["Silhouette"] or 0})
            except Exception:
                sil_rows.append({"Activation": act_n, "Silhouette": 0})

        df_sil = pd.DataFrame(sil_rows).sort_values("Silhouette", ascending=False)
        fig_sil = px.bar(
            df_sil, x="Activation", y="Silhouette",
            color="Silhouette",
            color_continuous_scale="Tealgrn",
            text=df_sil["Silhouette"].apply(lambda v: f"{v:.3f}"),
        )
        fig_sil.update_traces(textposition="outside")
        fig_sil.update_layout(
            paper_bgcolor="#0d1117", plot_bgcolor="#111827",
            font=dict(color="#94a3b8"), showlegend=False,
            coloraxis_showscale=False,
            margin=dict(l=20, r=10, t=20, b=80), height=260,
            xaxis=dict(tickangle=-35),
        )
        st.plotly_chart(fig_sil, use_container_width=True)


# ─── TAB 4: All Activations Guide ───────────────────────────
with tab4:
    st.markdown("#### 📚 Activation Functions — Complete Reference")
    st.markdown(
        '<p style="color:#64748b;">Every activation listed below, with formula, '
        'anti-gravity effect, and clustering use-case.</p>',
        unsafe_allow_html=True,
    )

    cols_per_row = 2
    items = list(ACTIVATION_META.items())
    for i in range(0, len(items), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for j, (a_name, a_meta) in enumerate(items[i : i + cols_per_row]):
            with row_cols[j]:
                badge_html = f'<span class="badge {a_meta["badge"]}">{a_name}</span>'
                st.markdown(badge_html, unsafe_allow_html=True)
                st.plotly_chart(activation_curve_fig(a_name), use_container_width=True)
                with st.expander("📖 Insight & Use Case"):
                    st.markdown(
                        f'<div class="formula-box">{a_meta["formula"]}</div>'
                        f'<div class="info-panel" style="margin-top:8px;">'
                        f'{a_meta["insight"]}<br><br>'
                        f'<strong style="color:#6ee7b7;">Use Case:</strong> {a_meta["usecase"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )


# ════════════════════════════════════════════════════════════
#  FOOTER
# ════════════════════════════════════════════════════════════

st.markdown('<hr class="divider">', unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center;color:#1e3a5f;font-size:0.75rem;">'
    'ActivCluster · scikit-learn · Plotly · Streamlit · '
    'Activation Functions as Anti-Gravity Transformations for Clustering'
    '</p>',
    unsafe_allow_html=True,
)