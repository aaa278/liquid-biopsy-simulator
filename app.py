import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import plotly.graph_objects as go

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="OncoTrace | Epigenetic Liquid Biopsy Lab",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- MOOD BOARD CSS: SOFT AURA + EDITORIAL STUDY JOURNAL ---
st.markdown("""
<style>
    @import url('https://googleapis.com');

    .stApp {
        background-color: #FDFBF9;
        background-image: radial-gradient(#E8DCD8 0.75px, transparent 0.75px);
        background-size: 22px 22px;
        color: #2D2327;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Soft Aura Hero Banner */
    .aura-hero {
        background: radial-gradient(circle at 22% 30%, #F9D5CE 0%, #F3B8B2 38%, #E5C1C5 72%, #D8CFD8 100%);
        padding: 2.3rem 2.5rem;
        border-radius: 24px;
        color: #3D1E26;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 32px rgba(139, 38, 62, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.7);
        position: relative;
    }
    .aura-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.75);
        color: #7A2339;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        border: 1px solid rgba(139, 38, 62, 0.2);
        margin-bottom: 0.75rem;
    }
    .aura-title {
        font-family: 'Cormorant Garamond', serif;
        font-size: 2.65rem;
        font-weight: 700;
        line-height: 1.1;
        margin: 0 0 0.5rem 0;
        color: #2E131B;
    }
    .aura-sub {
        font-size: 0.98rem;
        color: #4A2B33;
        margin: 0;
        max-width: 780px;
        line-height: 1.55;
    }

    /* Study-Note Section Headers */
    .journal-header {
        font-family: 'Cormorant Garamond', serif;
        font-size: 1.55rem;
        font-weight: 700;
        color: #2E131B;
        margin-bottom: 0.15rem;
    }
    .journal-sub {
        font-size: 0.86rem;
        color: #6E5A60;
        margin-bottom: 1rem;
    }

    /* Diagnostic Readout Cards */
    .diag-berry {
        background: linear-gradient(135deg, #FBE9EC 0%, #F6D5DC 100%);
        border-left: 5px solid #8B263E;
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(139, 38, 62, 0.07);
    }
    .diag-sage {
        background: linear-gradient(135deg, #EBF3EF 0%, #DCEAE3 100%);
        border-left: 5px solid #4A7C68;
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(74, 124, 104, 0.07);
    }
    .diag-tag {
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }
    .diag-main {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
    }

    /* Editorial Metric Cards */
    .soft-metric {
        background: #FFFFFF;
        border: 1px solid #EADFE2;
        border-radius: 16px;
        padding: 0.85rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(45, 35, 39, 0.03);
    }
    .soft-metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #7A666C;
        margin-bottom: 0.2rem;
    }
    .soft-metric-val {
        font-size: 1.35rem;
        font-weight: 700;
    }

    /* Illustrated Study-Note Cards */
    .note-card {
        background: #FFFFFF;
        border: 1px solid #E8D9DD;
        border-top: 4px solid #C97B84;
        border-radius: 16px;
        padding: 1.2rem;
        height: 100%;
        box-shadow: 0 4px 12px rgba(45, 35, 39, 0.04);
    }
    .note-badge {
        display: inline-block;
        background: #F9EBE9;
        color: #8B263E;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .note-title {
        font-family: 'Cormorant Garamond', serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #2E131B;
        margin-bottom: 0.4rem;
    }
    .note-text {
        font-size: 0.86rem;
        color: #57464B;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD DATA & TRAIN CALIBRATED AI MODEL ---
@st.cache_resource
def load_assets():
    df = pd.read_csv("liquid_biopsy_data.csv")
    gene_cols = ["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]

    healthy_rows = df[df["True_Status"] == "Healthy"][gene_cols].values
    lung_rows = df[df["True_Status"] == "Lung_Cancer"][gene_cols].values
    colon_rows = df[df["True_Status"] == "Colon_Cancer"][gene_cols].values

    rng = np.random.default_rng(42)
    X_train, y_train = [], []

    for i in range(300):
        base = healthy_rows[i % len(healthy_rows)] + rng.normal(0, 0.008, 3)
        X_train.append(np.clip(base, 0.0, 1.0))
        y_train.append("Healthy")

    for i in range(300):
        frac = rng.uniform(0.005, 0.20)
        mix = (1.0 - frac) * healthy_rows[i % len(healthy_rows)] + frac * lung_rows[i % len(lung_rows)] + rng.normal(0, 0.008, 3)
        X_train.append(np.clip(mix, 0.0, 1.0))
        y_train.append("Lung_Cancer")

    for i in range(300):
        frac = rng.uniform(0.005, 0.20)
        mix = (1.0 - frac) * healthy_rows[i % len(healthy_rows)] + frac * colon_rows[i % len(colon_rows)] + rng.normal(0, 0.008, 3)
        X_train.append(np.clip(mix, 0.0, 1.0))
        y_train.append("Colon_Cancer")

    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    model.fit(pd.DataFrame(X_train, columns=gene_cols), y_train)
    return df, model

df, model = load_assets()

healthy_mean = df[df["True_Status"] == "Healthy"][["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]].mean()
lung_mean = df[df["True_Status"] == "Lung_Cancer"][["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]].mean()
colon_mean = df[df["True_Status"] == "Colon_Cancer"][["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]].mean()

# --- HELPER: 3D ORGAN & TUMOR STAGE MODEL ---
def build_3d_organ(organ_type, ctdna_pct):
    u = np.linspace(0, 2 * np.pi, 45)
    v = np.linspace(0, np.pi, 35)
    U, V = np.meshgrid(u, v)

    if organ_type == "Lung Tumor":
        # Sculpted 3D Lung Lobe Geometry
        X = 1.15 * np.sin(V) * np.cos(U)
        Y = 0.85 * np.sin(V) * np.sin(U)
        Z = 1.65 * np.cos(V) + 0.25 * np.sin(V) * np.cos(U)
        organ_color = [[0, "#E7C6C8"], [1, "#D89A9E"]]
        tumor_center = (0.35, 0.25, 0.35)
        title_txt = "3D Lung Lobe Tissue Model (Drag to Rotate)"
    else:
        # Sculpted 3D Curved Colon Segment Geometry
        t = np.linspace(-1.2, 1.2, 45)
        theta = np.linspace(0, 2 * np.pi, 35)
        T, TH = np.meshgrid(t, theta)
        r_tube = 0.55 + 0.06 * np.sin(6 * T)  # haustral folds
        X = T
        Y = 0.45 * np.sin(1.4 * T) + r_tube * np.cos(TH)
        Z = r_tube * np.sin(TH)
        organ_color = [[0, "#EBC8BE"], [1, "#D49B8E"]]
        tumor_center = (0.2, 0.35, 0.32)
        title_txt = "3D Colon Mucosa Model (Drag to Rotate)"

    fig = go.Figure()

    # Translucent Healthy Organ Tissue
    fig.add_trace(go.Surface(
        x=X, y=Y, z=Z,
        colorscale=organ_color,
        showscale=False,
        opacity=0.38,
        name="Healthy Tissue",
        hoverinfo="skip"
    ))

    # Dynamic 3D Tumor Mass & Shedding ctDNA Particles
    if ctdna_pct > 0:
        # Radius scales with tumor stage / shedding fraction
        r_tumor = 0.16 + (ctdna_pct / 20.0) * 0.48
        tu = np.linspace(0, 2 * np.pi, 28)
        tv = np.linspace(0, np.pi, 22)
        TU, TV = np.meshgrid(tu, tv)
        # Irregular lobulated tumor surface
        irregular = 1.0 + 0.14 * np.sin(4 * TU) * np.sin(3 * TV)
        TX = tumor_center[0] + r_tumor * irregular * np.sin(TV) * np.cos(TU)
        TY = tumor_center[1] + r_tumor * irregular * np.sin(TV) * np.sin(TU)
        TZ = tumor_center[2] + r_tumor * irregular * np.cos(TV)

        fig.add_trace(go.Surface(
            x=TX, y=TY, z=TZ,
            colorscale=[[0, "#9E2A47"], [1, "#590D22"]],
            showscale=False,
            opacity=0.92,
            name="Primary Tumor Mass"
        ))

        # Shedding ctDNA fragments floating outward
        rng = np.random.default_rng(7)
        n_particles = max(6, int(ctdna_pct * 3))
        px = tumor_center[0] + rng.normal(0, 0.35, n_particles)
        py = tumor_center[1] + rng.normal(0, 0.35, n_particles)
        pz = tumor_center[2] + rng.normal(0, 0.35, n_particles)

        fig.add_trace(go.Scatter3d(
            x=px, y=py, z=pz,
            mode="markers",
            marker=dict(size=4.5, color="#8B263E", opacity=0.85),
            name="Shed ctDNA Fragments"
        ))

    stage_label = (
        "Healthy Tissue (No Lesion)" if ctdna_pct == 0 else
        "Stage I Micro-Lesion (<1% ctDNA)" if ctdna_pct <= 1.5 else
        "Stage II Localized Mass (1.5–6% ctDNA)" if ctdna_pct <= 6.0 else
        "Stage III Invasive Tumor (>6% ctDNA)"
    )

    fig.update_layout(
        title=dict(text=f"<b>{title_txt}</b><br><span style='font-size:11px;color:#7A2339;'>{stage_label}</span>", font=dict(size=13, color="#2E131B")),
        height=320,
        margin=dict(l=0, r=0, t=45, b=0),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.55, y=1.45, z=1.1))
        )
    )
    return fig

# --- HELPER: INTERACTIVE DNA METHYLATION ANIMATION (TAB 2) ---
def build_methylation_animation():
    x_bases = np.linspace(1, 10, 18)
    y_top = np.sin(x_bases * 0.85) * 0.45 + 1.0
    y_bot = -np.sin(x_bases * 0.85) * 0.45 - 1.0

    # CpG Methylation target positions (indices 4, 7, 10, 13)
    cpg_idx = [4, 7, 10, 13]
    cpg_x = x_bases[cpg_idx]
    cpg_y = y_top[cpg_idx] + 0.38

    stages = [
        {
            "name": "1. Healthy Gene (ON)",
            "desc": "<b>Stage 1 — Healthy Cell:</b> Promoter CpG sites are unmethylated (open). RNA Polymerase binds smoothly and transcribes the Tumor Suppressor ('Brake') gene.",
            "poly_x": [2.2], "poly_y": [1.55], "poly_color": "#4A7C68",
            "methyl_size": 0, "methyl_color": "rgba(139,38,62,0)",
            "base_labels": ["C" if i in cpg_idx else "•" for i in range(len(x_bases))],
            "base_colors": ["#4A7C68" if i in cpg_idx else "#94A3B8" for i in range(len(x_bases))]
        },
        {
            "name": "2. Hypermethylation (OFF)",
            "desc": "<b>Stage 2 — Cancer Transformation:</b> Methyl groups (-CH₃ crimson tags) attach to CpG cytosines, physically blocking RNA Polymerase and silencing the Brake gene.",
            "poly_x": [1.3], "poly_y": [1.85], "poly_color": "#CBD5E1",
            "methyl_size": 18, "methyl_color": "#8B263E",
            "base_labels": ["5mC" if i in cpg_idx else "•" for i in range(len(x_bases))],
            "base_colors": ["#8B263E" if i in cpg_idx else "#94A3B8" for i in range(len(x_bases))]
        },
        {
            "name": "3. Bisulfite Conversion",
            "desc": "<b>Stage 3 — Lab Bisulfite Treatment:</b> Sodium bisulfite converts unmethylated C → T (blue), while methylated 5mC stays protected as C (berry), locking in the epigenetic code.",
            "poly_x": [1.3], "poly_y": [1.85], "poly_color": "rgba(0,0,0,0)",
            "methyl_size": 18, "methyl_color": "#8B263E",
            "base_labels": ["C" if i in cpg_idx else ("T" if i in [2, 6, 15] else "•") for i in range(len(x_bases))],
            "base_colors": ["#8B263E" if i in cpg_idx else ("#3B82F6" if i in [2, 6, 15] else "#94A3B8") for i in range(len(x_bases))]
        },
        {
            "name": "4. NGS & AI Pattern Match",
            "desc": "<b>Stage 4 — Sequencing & AI Classification:</b> Next-Generation Sequencing reads the C vs. T barcode across thousands of cfDNA fragments to detect cancer and Tissue of Origin.",
            "poly_x": [8.5], "poly_y": [1.65], "poly_color": "#7A2339",
            "methyl_size": 18, "methyl_color": "#8B263E",
            "base_labels": ["C" if i in cpg_idx else ("T" if i in [2, 6, 15] else "•") for i in range(len(x_bases))],
            "base_colors": ["#8B263E" if i in cpg_idx else ("#3B82F6" if i in [2, 6, 15] else "#94A3B8") for i in range(len(x_bases))]
        }
    ]

    def make_traces(st_obj):
        rungs_x, rungs_y = [], []
        for xb, yt, yb in zip(x_bases, y_top, y_bot):
            rungs_x.extend([xb, xb, None])
            rungs_y.extend([yb, yt, None])

        return [
            # Base-pair rungs
            go.Scatter(x=rungs_x, y=rungs_y, mode="lines", line=dict(color="#D6C7CC", width=2), hoverinfo="skip", showlegend=False),
            # Sugar-phosphate backbones
            go.Scatter(x=x_bases, y=y_top, mode="lines+markers+text", text=st_obj["base_labels"], textposition="top center",
                       line=dict(color="#57464B", width=4), marker=dict(size=9, color=st_obj["base_colors"]),
                       textfont=dict(size=11, color="#2E131B"), name="Coding Strand"),
            go.Scatter(x=x_bases, y=y_bot, mode="lines+markers", line=dict(color="#8C7A80", width=4),
                       marker=dict(size=7, color="#8C7A80"), name="Template Strand"),
            # Methyl (-CH3) Tags
            go.Scatter(x=cpg_x, y=cpg_y, mode="markers+text", text=["-CH₃"]*4, textposition="middle center",
                       textfont=dict(size=8, color="white"),
                       marker=dict(size=st_obj["methyl_size"], color=st_obj["methyl_color"], line=dict(width=1.5, color="white")),
                       name="Methyl Tags (-CH₃)"),
            # RNA Polymerase / AI Scanner Orb
            go.Scatter(x=st_obj["poly_x"], y=st_obj["poly_y"], mode="markers+text",
                       text=["RNA Pol / Scanner"], textposition="top center",
                       marker=dict(size=24, color=st_obj["poly_color"], opacity=0.85, line=dict(width=2, color="white")),
                       name="Active Enzyme / Sequencer")
        ]

    fig = go.Figure(
        data=make_traces(stages[0]),
        frames=[
            go.Frame(
                data=make_traces(s),
                name=s["name"],
                layout=go.Layout(annotations=[dict(
                    x=0.5, y=-0.22, xref="paper", yref="paper",
                    text=s["desc"], showarrow=False, font=dict(size=13, color="#2E131B")
                )])
            ) for s in stages
        ]
    )

    sliders = [dict(
        active=0,
        yanchor="top", y=-0.34,
        xanchor="left", x=0.05, len=0.9,
        pad=dict(b=10, t=10),
        currentvalue=dict(prefix="Current Step: ", visible=True, xanchor="center", font=dict(size=13, color="#8B263E")),
        steps=[dict(method="animate", args=[[s["name"]], dict(mode="immediate", frame=dict(duration=600, redraw=True))], label=s["name"]) for s in stages]
    )]

    fig.update_layout(
        title=dict(text="Interactive Molecular Timeline: Epigenetic Silencing & Bisulfite Sequencing", font=dict(size=15, color="#2E131B")),
        xaxis=dict(range=[0.5, 10.5], visible=False),
        yaxis=dict(range=[-1.8, 2.5], visible=False),
        height=410,
        margin=dict(l=20, r=20, t=55, b=125),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
        annotations=[dict(
            x=0.5, y=-0.22, xref="paper", yref="paper",
            text=stages[0]["desc"], showarrow=False, font=dict(size=13, color="#2E131B")
        )],
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.05, y=1.14,
            buttons=[
                dict(label="▶ Play Animation", method="animate",
                     args=[None, dict(frame=dict(duration=1800, redraw=True), fromcurrent=True, transition=dict(duration=400))]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")])
            ]
        )],
        sliders=sliders
    )
    return fig

# --- HERO BANNER ---
st.markdown("""
<div class="aura-hero">
    <div class="aura-pill">Epigenetic Diagnostics &amp; Computational Biology</div>
    <div class="aura-title">🧬 OncoTrace: Liquid Biopsy ctDNA Simulator</div>
    <p class="aura-sub">
        An interactive simulation modeling how Multi-Cancer Early Detection (MCED) blood assays separate circulating tumor DNA (ctDNA) from healthy cell-free DNA, decode methylation barcodes, and localize Tissue of Origin.
    </p>
</div>
""", unsafe_allow_html=True)

# --- TABS ---
tab1, tab2 = st.tabs(["🩸 Interactive Blood Draw & 3D Organ Lab", "🔬 Epigenetic Mechanism Animation & Economics"])

with tab1:
    col_controls, col_3d, col_results = st.columns([1.05, 1.0, 1.25], gap="medium")

    # === PART A: BLOOD DRAW SIMULATOR ===
    with col_controls:
        st.markdown('<div class="journal-header">1. Plasma Mixer</div>', unsafe_allow_html=True)
        st.markdown('<div class="journal-sub">Pick a patient preset or dial in tumor DNA shedding.</div>', unsafe_allow_html=True)

        preset = st.selectbox(
            "Clinical Patient Preset",
            [
                "Custom Blood Sample",
                "Healthy Control (0.0% ctDNA)",
                "Stage I Early Lung Cancer (0.5% ctDNA)",
                "Stage II Colon Cancer (3.0% ctDNA)",
                "Stage III Advanced Lung Cancer (12.0% ctDNA)"
            ]
        )

        if preset == "Healthy Control (0.0% ctDNA)":
            default_tissue, default_frac = "Lung Tumor", 0.0
        elif preset == "Stage I Early Lung Cancer (0.5% ctDNA)":
            default_tissue, default_frac = "Lung Tumor", 0.5
        elif preset == "Stage II Colon Cancer (3.0% ctDNA)":
            default_tissue, default_frac = "Colon Tumor", 3.0
        elif preset == "Stage III Advanced Lung Cancer (12.0% ctDNA)":
            default_tissue, default_frac = "Lung Tumor", 12.0
        else:
            default_tissue, default_frac = "Lung Tumor", 4.0

        tumor_type = st.radio(
            "Primary Tumor Site",
            ["Lung Tumor", "Colon Tumor"],
            index=0 if default_tissue == "Lung Tumor" else 1,
            horizontal=True
        )

        tumor_fraction_pct = st.slider(
            "Tumor DNA Fraction (% ctDNA)",
            min_value=0.0,
            max_value=20.0,
            value=default_frac,
            step=0.1
        )

        frac = tumor_fraction_pct / 100.0
        tumor_profile = lung_mean if tumor_type == "Lung Tumor" else colon_mean
        mixed_sample = (1.0 - frac) * healthy_mean + frac * tumor_profile
        input_df = pd.DataFrame([mixed_sample])

        healthy_pct = 100.0 - tumor_fraction_pct
        fig_plasma = go.Figure()
        fig_plasma.add_trace(go.Bar(
            y=["Plasma"], x=[healthy_pct], name=f"Healthy cfDNA ({healthy_pct:.1f}%)",
            orientation="h", marker=dict(color="#52796F")
        ))
        fig_plasma.add_trace(go.Bar(
            y=["Plasma"], x=[tumor_fraction_pct], name=f"Tumor ctDNA ({tumor_fraction_pct:.1f}%)",
            orientation="h", marker=dict(color="#8B263E")
        ))
        fig_plasma.update_layout(
            barmode="stack",
            height=105,
            margin=dict(l=0, r=0, t=26, b=0),
            title=dict(text="Blood Tube DNA Composition", font=dict(size=12, color="#4A2B33")),
            xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False, zeroline=False),
            yaxis=dict(showticklabels=False, showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=-0.42, xanchor="left", x=0, font=dict(size=11)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_plasma, use_container_width=True, config={"displayModeBar": False})

    # === PART B: INTERACTIVE 3D ORGAN VIEWER ===
    with col_3d:
        st.markdown('<div class="journal-header">2. 3D Organ &amp; Stage View</div>', unsafe_allow_html=True)
        st.markdown('<div class="journal-sub">Click &amp; drag to inspect tumor progression in 3D.</div>', unsafe_allow_html=True)
        fig_3d = build_3d_organ(tumor_type, tumor_fraction_pct)
        st.plotly_chart(fig_3d, use_container_width=True, config={"displayModeBar": False})

    # === PART C: AI DIAGNOSIS & CONFIDENCE METER ===
    with col_results:
        st.markdown('<div class="journal-header">3. AI Tissue of Origin Readout</div>', unsafe_allow_html=True)
        st.markdown('<div class="journal-sub">Random Forest classifier trained on plasma methylation mixtures.</div>', unsafe_allow_html=True)

        probs = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        prob_dict = dict(zip(classes, probs))

        healthy_prob = prob_dict.get("Healthy", 0.0) * 100
        lung_prob = prob_dict.get("Lung_Cancer", 0.0) * 100
        colon_prob = prob_dict.get("Colon_Cancer", 0.0) * 100
        cancer_signal_prob = lung_prob + colon_prob

        top_tissue = "Lung" if lung_prob >= colon_prob else "Colon"
        top_tissue_conf = max(lung_prob, colon_prob)

        if cancer_signal_prob >= 50.0:
            st.markdown(f"""
            <div class="diag-berry">
                <div class="diag-tag" style="color:#8B263E;">🚨 Diagnostic Result</div>
                <div class="diag-main" style="color:#590D22;">SIGNAL DETECTED — {top_tissue} ({top_tissue_conf:.1f}%)</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="diag-sage">
                <div class="diag-tag" style="color:#3A6351;">✅ Diagnostic Result</div>
                <div class="diag-main" style="color:#234235;">NO SIGNAL DETECTED ({healthy_prob:.1f}% Normal)</div>
            </div>
            """, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"""
            <div class="soft-metric">
                <div class="soft-metric-label">Normal</div>
                <div class="soft-metric-val" style="color:#52796F;">{healthy_prob:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""
            <div class="soft-metric">
                <div class="soft-metric-label">Lung</div>
                <div class="soft-metric-val" style="color:#8B263E;">{lung_prob:.1f}%</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""
            <div class="soft-metric">
                <div class="soft-metric-label">Colon</div>
                <div class="soft-metric-val" style="color:#B56576;">{colon_prob:.1f}%</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        st.progress(int(min(max(cancer_signal_prob, 0), 100)))

        if 0.0 < tumor_fraction_pct <= 1.2 and cancer_signal_prob < 50.0:
            st.warning(
                f"**Early-Stage Detection Limit:** At **{tumor_fraction_pct:.1f}% ctDNA**, healthy background DNA "
                f"(**{100-tumor_fraction_pct:.1f}%**) dilutes the tumor signature below threshold—illustrating why Stage I sensitivity is oncology's hardest engineering hurdle."
            )

    st.divider()

    # === EPIGENETIC BIOMARKER COMPARISON CHART ===
    st.markdown('<div class="journal-header">4. Epigenetic Methylation Landscape (Patient vs. Healthy Reference)</div>', unsafe_allow_html=True)
    st.markdown('<div class="journal-sub">Beta-value scale: 0.0 = Unmethylated (Gene ON) → 1.0 = Hypermethylated (Gene Silenced / OFF).</div>', unsafe_allow_html=True)

    gene_labels = [
        "Tumor Suppressor ('Brake') Gene<br><i>Hypermethylated in Cancer</i>",
        "Lung Tissue Identity Locus<br><i>Unmethylated in Lung Cells</i>",
        "Colon Tissue Identity Locus<br><i>Unmethylated in Colon Cells</i>"
    ]
    healthy_vals = [
        healthy_mean["Brake_Gene_1_Methylation"],
        healthy_mean["Lung_ID_Gene_Methylation"],
        healthy_mean["Colon_ID_Gene_Methylation"]
    ]
    patient_vals = [
        mixed_sample["Brake_Gene_1_Methylation"],
        mixed_sample["Lung_ID_Gene_Methylation"],
        mixed_sample["Colon_ID_Gene_Methylation"]
    ]

    fig_bar = go.Figure(data=[
        go.Bar(
            name="Healthy Reference Baseline",
            x=gene_labels,
            y=healthy_vals,
            marker_color="#B8B0B4",
            text=[f"{v:.2f}" for v in healthy_vals],
            textposition="outside"
        ),
        go.Bar(
            name="Simulated Patient Blood Draw",
            x=gene_labels,
            y=patient_vals,
            marker_color="#52796F" if cancer_signal_prob < 50 else "#8B263E",
            text=[f"{v:.2f}" for v in patient_vals],
            textposition="outside"
        )
    ])
    fig_bar.update_layout(
        barmode="group",
        bargap=0.3,
        yaxis=dict(title="Methylation Beta-Value (0.0 – 1.0)", range=[0, 1.15], gridcolor="#EFE6E9"),
        xaxis=dict(tickfont=dict(size=13, color="#2E131B")),
        height=360,
        margin=dict(t=25, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

# === TAB 2: INTERACTIVE METHYLATION ANIMATION & ECONOMICS ===
with tab2:
    st.markdown('<div class="journal-header">Interactive DNA Methylation &amp; Sequencing Animation</div>', unsafe_allow_html=True)
    st.markdown('<div class="journal-sub">Press <b>▶ Play Animation</b> or drag the timeline slider below the DNA strand to step through the wet-lab mechanism.</div>', unsafe_allow_html=True)

    fig_anim = build_methylation_animation()
    st.plotly_chart(fig_anim, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    st.markdown('<div class="journal-header">4-Step Diagnostic Study Notes</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("""
        <div class="note-card">
            <div class="note-badge">Step 01 • Liquid Biopsy</div>
            <div class="note-title">cfDNA Isolation</div>
            <div class="note-text">Apoptotic healthy and tumor cells shed ~160 bp DNA fragments into plasma. Centrifugation isolates cell-free DNA (cfDNA) from a standard 10 mL blood draw.</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="note-card">
            <div class="note-badge">Step 02 • Chemistry</div>
            <div class="note-title">Bisulfite Conversion</div>
            <div class="note-text">Sodium bisulfite converts unmethylated cytosines (C) into uracil/thymine (T) while leaving methylated 5-mC tags intact so sequencers can read them.</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="note-card">
            <div class="note-badge">Step 03 • Sequencing</div>
            <div class="note-title">Ultra-Deep NGS</div>
            <div class="note-text">Next-Generation Sequencing reads >100,000 targeted CpG methylation regions at high depth to catch rare tumor fragments (<1% of total plasma DNA).</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="note-card">
            <div class="note-badge">Step 04 • Machine Learning</div>
            <div class="note-title">Tissue Localization</div>
            <div class="note-text">Trained classifiers detect hypermethylated tumor suppressor genes and match tissue-specific hypomethylation patterns to pinpoint the organ of origin.</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    col_econ1, col_econ2 = st.columns([1.2, 1], gap="large")
    with col_econ1:
        st.markdown('<div class="journal-header">Health Economics: Why Do MCED Tests Cost ~$799–$949?</div>', unsafe_allow_html=True)
        st.markdown("""
        * **Needle-in-a-Haystack Sequencing Depth:** Early Stage I tumors often shed **<0.5% ctDNA**. Detecting a handful of methylated molecules requires sequencing each sample at massive depth (30x–100x+ coverage), multiplying compute and reagent costs.
        * **Targeted Capture & Error Suppression:** Commercial assays use custom hybridization probes and Unique Molecular Identifiers (UMIs) to eliminate PCR errors before sequencing.
        * **Clinical Trial Amortization:** Multi-year prospective trials across tens of thousands of patients (such as PATHFINDER and NHS-Galleri) represent hundreds of millions of dollars in clinical validation costs.
        """)
    with col_econ2:
        fig_cost = go.Figure(go.Pie(
            labels=["Ultra-Deep NGS & Compute", "Bisulfite/Enzymatic Reagents", "Clinical Trial R&D Amortization", "Clinical Lab Operations"],
            values=[42, 23, 22, 13],
            hole=0.54,
            marker=dict(colors=["#6D2E46", "#A26769", "#D5B9B2", "#52796F"])
        ))
        fig_cost.update_layout(
            title=dict(text="Illustrative Cost Breakdown (~$899 Assay)", font=dict(size=14, color="#2E131B")),
            height=290,
            margin=dict(t=40, b=10, l=10, r=10),
            showlegend=True,
            legend=dict(font=dict(size=11)),
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_cost, use_container_width=True, config={"displayModeBar": False})
