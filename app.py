import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import plotly.graph_objects as go

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="OncoTrace | Liquid Biopsy ctDNA Simulator",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM BIOTECH UI STYLING ---
st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0F766E 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.2);
        color: #5EEAD4;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        border: 1px solid rgba(94, 234, 212, 0.35);
        margin-bottom: 0.75rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 1rem;
        color: #CBD5E1;
        margin: 0;
        max-width: 780px;
        line-height: 1.5;
    }

    .panel-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .panel-sub {
        font-size: 0.88rem;
        color: #64748B;
        margin-bottom: 1rem;
    }

    .diag-detected {
        background: linear-gradient(135deg, #FFF1F2 0%, #FFE4E6 100%);
        border-left: 6px solid #E11D48;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(225, 29, 72, 0.08);
    }
    .diag-clear {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border-left: 6px solid #059669;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(5, 150, 105, 0.08);
    }
    .diag-label {
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .diag-value {
        font-size: 1.55rem;
        font-weight: 800;
        margin: 0;
    }

    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
    }
    .metric-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .metric-num {
        font-size: 1.5rem;
        font-weight: 800;
        color: #0F172A;
    }

    .step-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #0D9488;
        border-radius: 14px;
        padding: 1.25rem;
        height: 100%;
    }
    .step-num {
        font-size: 0.75rem;
        font-weight: 800;
        color: #0D9488;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .step-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.3rem 0 0.5rem 0;
    }
    .step-desc {
        font-size: 0.88rem;
        color: #475569;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD DATA & TRAIN AI ON REALISTIC PLASMA MIXTURES ---
@st.cache_resource
def load_assets():
    df = pd.read_csv("liquid_biopsy_data.csv")
    gene_cols = ["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]
    
    healthy_rows = df[df["True_Status"] == "Healthy"][gene_cols].values
    lung_rows = df[df["True_Status"] == "Lung_Cancer"][gene_cols].values
    colon_rows = df[df["True_Status"] == "Colon_Cancer"][gene_cols].values

    rng = np.random.default_rng(42)
    X_train, y_train = [], []

    # 300 Healthy blood draws (0% ctDNA + sequencing noise)
    for i in range(300):
        base = healthy_rows[i % len(healthy_rows)] + rng.normal(0, 0.008, 3)
        X_train.append(np.clip(base, 0.0, 1.0))
        y_train.append("Healthy")

    # 300 Lung Cancer blood draws across realistic shedding fractions (0.5% to 20%)
    for i in range(300):
        frac = rng.uniform(0.005, 0.20)
        h_sample = healthy_rows[i % len(healthy_rows)]
        t_sample = lung_rows[i % len(lung_rows)]
        mix = (1.0 - frac) * h_sample + frac * t_sample + rng.normal(0, 0.008, 3)
        X_train.append(np.clip(mix, 0.0, 1.0))
        y_train.append("Lung_Cancer")

    # 300 Colon Cancer blood draws across realistic shedding fractions (0.5% to 20%)
    for i in range(300):
        frac = rng.uniform(0.005, 0.20)
        h_sample = healthy_rows[i % len(healthy_rows)]
        t_sample = colon_rows[i % len(colon_rows)]
        mix = (1.0 - frac) * h_sample + frac * t_sample + rng.normal(0, 0.008, 3)
        X_train.append(np.clip(mix, 0.0, 1.0))
        y_train.append("Colon_Cancer")

    X_train_df = pd.DataFrame(X_train, columns=gene_cols)
    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    model.fit(X_train_df, y_train)
    return df, model

df, model = load_assets()

healthy_mean = df[df["True_Status"] == "Healthy"][["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]].mean()
lung_mean = df[df["True_Status"] == "Lung_Cancer"][["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]].mean()
colon_mean = df[df["True_Status"] == "Colon_Cancer"][["Brake_Gene_1_Methylation", "Lung_ID_Gene_Methylation", "Colon_ID_Gene_Methylation"]].mean()

# --- HERO BANNER ---
st.markdown("""
<div class="hero-box">
    <div class="hero-badge">Epigenetic Diagnostics &amp; ML Simulator</div>
    <div class="hero-title">🧬 OncoTrace: Liquid Biopsy ctDNA Simulator</div>
    <p class="hero-sub">
        Simulate how Multi-Cancer Early Detection (MCED) blood tests isolate circulating tumor DNA (ctDNA) from normal cell-free DNA, decode epigenetic methylation patterns, and predict Tissue of Origin.
    </p>
</div>
""", unsafe_allow_html=True)

# --- TABS ---
tab1, tab2 = st.tabs(["🩸 Interactive Blood Draw Lab", "🔬 Epigenetic Mechanism & Economics"])

with tab1:
    col_controls, col_results = st.columns([1.05, 1.35], gap="large")

    # === PART A: BLOOD DRAW SIMULATOR ===
    with col_controls:
        st.markdown('<div class="panel-header">1. Blood Draw &amp; Plasma Mixer</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-sub">Select a clinical patient preset or dial in the circulating tumor DNA fraction.</div>', unsafe_allow_html=True)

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
            "Primary Tumor Origin in Body",
            ["Lung Tumor", "Colon Tumor"],
            index=0 if default_tissue == "Lung Tumor" else 1,
            horizontal=True
        )

        tumor_fraction_pct = st.slider(
            "Tumor DNA Shedding Fraction (% ctDNA in Plasma)",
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
            y=["Plasma cfDNA"], x=[healthy_pct], name=f"Healthy cfDNA ({healthy_pct:.1f}%)",
            orientation="h", marker=dict(color="#0D9488", line=dict(width=0))
        ))
        fig_plasma.add_trace(go.Bar(
            y=["Plasma cfDNA"], x=[tumor_fraction_pct], name=f"Tumor ctDNA ({tumor_fraction_pct:.1f}%)",
            orientation="h", marker=dict(color="#E11D48", line=dict(width=0))
        ))
        fig_plasma.update_layout(
            barmode="stack",
            height=115,
            margin=dict(l=0, r=0, t=28, b=0),
            title=dict(text="Blood Tube DNA Composition", font=dict(size=13, color="#334155")),
            xaxis=dict(range=[0, 100], showticklabels=False, showgrid=False, zeroline=False),
            yaxis=dict(showticklabels=False, showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="left", x=0, font=dict(size=12)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_plasma, use_container_width=True, config={"displayModeBar": False})

    # === PART B: AI DIAGNOSIS & CONFIDENCE METER ===
    with col_results:
        st.markdown('<div class="panel-header">2. AI Classifier &amp; Tissue of Origin Readout</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-sub">Random Forest model analyzing multi-locus methylation beta-scores.</div>', unsafe_allow_html=True)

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
            <div class="diag-detected">
                <div class="diag-label" style="color:#BE123C;">🚨 Diagnostic Result</div>
                <div class="diag-value" style="color:#881337;">CANCER SIGNAL DETECTED — {top_tissue} Origin ({top_tissue_conf:.1f}%)</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="diag-clear">
                <div class="diag-label" style="color:#047857;">✅ Diagnostic Result</div>
                <div class="diag-value" style="color:#064E3B;">NO CANCER SIGNAL DETECTED ({healthy_prob:.1f}% Normal)</div>
            </div>
            """, unsafe_allow_html=True)

        g_col, m_col = st.columns([1.1, 1])

        with g_col:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=cancer_signal_prob,
                number={"suffix": "%", "font": {"size": 30, "color": "#0F172A"}},
                title={"text": "Cancer Signal Score", "font": {"size": 13, "color": "#475569"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                    "bar": {"color": "#E11D48" if cancer_signal_prob >= 50 else "#0D9488"},
                    "bgcolor": "#F1F5F9",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 50], "color": "#ECFDF5"},
                        {"range": [50, 100], "color": "#FFF1F2"}
                    ],
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.8,
                        "value": 50
                    }
                }
            ))
            fig_gauge.update_layout(height=205, margin=dict(l=15, r=15, t=35, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

        with m_col:
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:0.6rem;">
                <div class="metric-title">Normal Baseline Match</div>
                <div class="metric-num" style="color:#0D9488;">{healthy_prob:.1f}%</div>
            </div>
            <div class="metric-card" style="margin-bottom:0.6rem;">
                <div class="metric-title">Lung Signature Match</div>
                <div class="metric-num" style="color:#2563EB;">{lung_prob:.1f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-title">Colon Signature Match</div>
                <div class="metric-num" style="color:#D97706;">{colon_prob:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        if 0.0 < tumor_fraction_pct <= 1.2 and cancer_signal_prob < 50.0:
            st.warning(
                f"**Clinical Limit of Detection ('Aha!' Moment):** At **{tumor_fraction_pct:.1f}% ctDNA**, over "
                f"**{100-tumor_fraction_pct:.1f}%** of the blood DNA comes from healthy cells, masking the tumor methylation signal. "
                "This explains why Stage I early detection remains the central engineering challenge in liquid biopsy R&D."
            )

    st.divider()

    # === PART C: EPIGENETIC BIOMARKER COMPARISON CHART ===
    st.markdown('<div class="panel-header">3. Epigenetic Methylation Landscape (Patient vs. Healthy Reference)</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-sub">Beta-value scale: 0.0 = Unmethylated (Gene Active / ON) → 1.0 = Hypermethylated (Gene Silenced / OFF).</div>', unsafe_allow_html=True)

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
            marker_color="#94A3B8",
            text=[f"{v:.2f}" for v in healthy_vals],
            textposition="outside"
        ),
        go.Bar(
            name="Simulated Patient Blood Draw",
            x=gene_labels,
            y=patient_vals,
            marker_color="#0F766E" if cancer_signal_prob < 50 else "#E11D48",
            text=[f"{v:.2f}" for v in patient_vals],
            textposition="outside"
        )
    ])
    fig_bar.update_layout(
        barmode="group",
        bargap=0.28,
        yaxis=dict(title="Methylation Beta-Value (0.0 – 1.0)", range=[0, 1.15], gridcolor="#E2E8F0"),
        xaxis=dict(tickfont=dict(size=13)),
        height=390,
        margin=dict(t=25, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

# === TAB 2: BIOLOGY & COST EXPLAINER ===
with tab2:
    st.markdown('<div class="panel-header">4-Step Wet-Lab to AI Diagnostic Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-sub">How a standard 10 mL blood draw becomes a multi-cancer tissue-of-origin prediction.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">Step 01 • Blood Draw</div>
            <div class="step-title">cfDNA Isolation</div>
            <div class="step-desc">Dying healthy and tumor cells shed ~160 bp DNA fragments into plasma. Centrifuge spinning separates plasma cell-free DNA (cfDNA) from blood cells.</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">Step 02 • Chemistry</div>
            <div class="step-title">Bisulfite Conversion</div>
            <div class="step-desc">Sodium bisulfite converts unmethylated cytosines (C) into uracil/thymine (T) while leaving methylated 5-mC tags intact so sequencers can read them.</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">Step 03 • Sequencing</div>
            <div class="step-title">Ultra-Deep NGS</div>
            <div class="step-desc">Next-Generation Sequencing reads >100,000 targeted CpG methylation regions at high depth to catch rare tumor fragments (<1% of total DNA).</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">Step 04 • Machine Learning</div>
            <div class="step-title">Tissue Classification</div>
            <div class="step-desc">Trained classifiers detect hypermethylated tumor suppressor genes and match tissue-specific hypomethylation patterns to localize the organ.</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    col_econ1, col_econ2 = st.columns([1.2, 1], gap="large")
    with col_econ1:
        st.markdown('<div class="panel-header">Why Do Commercial MCED Tests Cost ~$799–$949?</div>', unsafe_allow_html=True)
        st.markdown("""
        * **Needle-in-a-Haystack Sequencing Depth:** Early Stage I tumors often shed **<0.5% ctDNA**. Detecting a handful of mutated or methylated molecules requires sequencing each sample at massive depth (30x–100x+ coverage), multiplying compute and reagent costs.
        * **Targeted Methylation Capture & Error Suppression:** Commercial assays use custom biotinylated hybridization probes and Unique Molecular Identifiers (UMIs) to eliminate PCR errors before sequencing.
        * **Clinical Trial Amortization:** Multi-year prospective studies across tens of thousands of patients (such as the PATHFINDER and NHS-Galleri trials) represent hundreds of millions of dollars in clinical validation costs.
        """)
    with col_econ2:
        fig_cost = go.Figure(go.Pie(
            labels=["Ultra-Deep NGS & Compute", "Enzymatic/Bisulfite Reagents", "Clinical Trial & R&D Amortization", "Clinical Lab Operations"],
            values=[42, 23, 22, 13],
            hole=0.52,
            marker=dict(colors=["#0F172A", "#0D9488", "#38BDF8", "#94A3B8"])
        ))
        fig_cost.update_layout(
            title=dict(text="Illustrative Cost Drivers (~$899 Assay)", font=dict(size=14, color="#0F172A")),
            height=290,
            margin=dict(t=40, b=10, l=10, r=10),
            showlegend=True,
            legend=dict(font=dict(size=11))
        )
        st.plotly_chart(fig_cost, use_container_width=True, config={"displayModeBar": False})
