"""Streamlit dashboard for the AI Resume Analyzer and Job Recommendation System."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from job_matcher import (
    WEIGHT_PREFERRED_SKILLS,
    WEIGHT_REQUIRED_SKILLS,
    WEIGHT_TFIDF_COSINE,
    RoleMatchResult,
    load_job_roles,
    match_custom_job_description,
    match_resume_to_roles,
    recommend_top_roles,
    results_to_dataframe,
)
from report_generator import (
    RESPONSIBLE_AI_DISCLAIMER,
    build_json_report,
    build_pdf_report,
    build_text_report,
    save_report_locally,
)
from resume_parser import (
    DEFAULT_MAX_FILE_SIZE_MB,
    ParsedResume,
    ResumeValidationError,
    extract_document_text,
    parse_resume,
    parse_resume_path,
    validate_resume_content,
)
from roadmap_generator import generate_skill_gap_and_roadmap
from skill_extractor import extract_skills, load_skill_dictionary
from text_cleaner import clean_text, detect_sections

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
SAMPLE_RESUMES_DIR = PROJECT_ROOT / "sample_resumes"
REPORTS_DIR = PROJECT_ROOT / "reports"
MAX_UPLOAD_SIZE_MB = float(os.getenv("MAX_UPLOAD_SIZE_MB", str(DEFAULT_MAX_FILE_SIZE_MB)))

# High-contrast dark palette (aligned with .streamlit/config.toml).
CHART_TEXT = "#F1F5F9"
CHART_MUTED = "#CBD5E1"
CHART_GRID = "rgba(148, 163, 184, 0.16)"
CHART_BG = "rgba(17, 27, 46, 0.0)"

st.set_page_config(
    page_title="AI Resume Analyzer | Job Recommendation System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main app canvas */
    .stApp {
        background: radial-gradient(circle at 12% 0%, #172554 0%, #0b1120 38%, #090e1a 100%);
        color: #f1f5f9;
    }

    /* Blend Streamlit's fixed top header bar seamlessly */
    header[data-testid="stHeader"] {
        background: rgba(11, 17, 32, 0.65) !important;
        backdrop-filter: blur(8px);
        height: 3.1rem !important;
    }

    /* Generous top padding so content never hides behind Streamlit's fixed header */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 4.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1280px;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background: #0d1526;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 1rem !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p {
        color: #e2e8f0;
    }

    .sidebar-brand {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.25), rgba(56, 189, 248, 0.10));
        border: 1px solid rgba(96, 165, 250, 0.35);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 1rem;
    }
    .sidebar-brand-title {
        font-size: 1.08rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.01em;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: #93c5fd;
        margin-top: 0.12rem;
    }

    /* Top branded hero header */
    .brand-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.9rem;
    }
    .brand-logo-wrap {
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    .brand-icon {
        width: 40px;
        height: 40px;
        border-radius: 11px;
        background: linear-gradient(135deg, #2563eb 0%, #38bdf8 100%);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.4);
    }
    .brand-name {
        font-size: 1.25rem;
        font-weight: 800;
        color: #f8fafc;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .brand-tagline {
        font-size: 0.78rem;
        color: #94a3b8;
        font-weight: 500;
    }
    .brand-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.35);
        color: #6ee7b7;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
    }

    .hero-banner {
        background: linear-gradient(125deg, #1e3a8a 0%, #1d4ed8 48%, #0284c7 100%);
        border: 1px solid rgba(147, 197, 253, 0.28);
        color: #ffffff;
        padding: 1.55rem 1.85rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(15, 23, 42, 0.42);
    }
    .hero-banner h1 {
        margin: 0 0 0.45rem 0;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #ffffff !important;
        line-height: 1.18;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.99rem;
        color: rgba(241, 245, 249, 0.92);
        max-width: 780px;
        line-height: 1.5;
    }

    /* Elevated dark glass KPI cards */
    .kpi-card {
        background: linear-gradient(180deg, #152138 0%, #111b2e 100%);
        border: 1px solid #24324d;
        border-top: 3px solid #38bdf8;
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
        margin-bottom: 0.65rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.3rem;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #93c5fd;
        margin-top: 0.28rem;
        font-weight: 500;
    }

    /* Onboarding step cards */
    .step-card {
        background: #111b2e;
        border: 1px solid #24324d;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    .step-num {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .step-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.28rem;
    }
    .step-desc {
        font-size: 0.87rem;
        color: #cbd5e1;
        line-height: 1.48;
    }

    /* Role recommendation cards */
    .role-card {
        background: linear-gradient(180deg, #16233b 0%, #111b2e 100%);
        border: 1px solid #283a59;
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        height: 100%;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.2);
    }
    .role-card-top {
        border: 1px solid #38bdf8;
        box-shadow: 0 8px 24px rgba(56, 189, 248, 0.14);
    }
    .role-rank {
        font-size: 0.78rem;
        color: #7dd3fc;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .role-title {
        font-size: 1.14rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.3rem 0 0.2rem 0;
    }
    .role-score {
        font-size: 1.9rem;
        font-weight: 800;
        color: #38bdf8;
        line-height: 1.1;
    }
    .role-meta {
        font-size: 0.84rem;
        color: #cbd5e1;
        margin-top: 0.45rem;
        line-height: 1.5;
    }

    /* Active resume strip */
    .resume-strip {
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(52, 211, 153, 0.35);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        color: #e2e8f0;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    .resume-strip strong {
        color: #6ee7b7;
    }

    /* Non-resume warning card */
    .reject-card {
        background: linear-gradient(180deg, rgba(127, 29, 29, 0.32), rgba(69, 10, 10, 0.24));
        border: 1px solid rgba(248, 113, 113, 0.55);
        border-left: 5px solid #ef4444;
        border-radius: 14px;
        padding: 1.2rem 1.35rem;
        margin: 0.8rem 0 1rem 0;
        color: #fee2e2;
    }
    .reject-title {
        font-size: 1.18rem;
        font-weight: 800;
        color: #fecaca;
        margin-bottom: 0.35rem;
    }
    .reject-body {
        font-size: 0.92rem;
        color: #fef2f2;
        line-height: 1.55;
    }

    /* Dark chart container framing */
    .chart-shell {
        background: #111b2e;
        border: 1px solid #24324d;
        border-radius: 14px;
        padding: 0.5rem 0.75rem 0.25rem 0.75rem;
        margin: 0.4rem 0 0.8rem 0;
    }

    /* Skill chips */
    .chip-group {
        margin-bottom: 0.75rem;
    }
    .chip {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.83rem;
        font-weight: 600;
        margin: 0.2rem 0.28rem 0.2rem 0;
    }
    .chip-found {
        background: rgba(16, 185, 129, 0.16);
        color: #6ee7b7;
        border: 1px solid rgba(52, 211, 153, 0.42);
    }
    .chip-missing {
        background: rgba(239, 68, 68, 0.16);
        color: #fca5a5;
        border: 1px solid rgba(248, 113, 113, 0.42);
    }
    .chip-pref {
        background: rgba(245, 158, 11, 0.16);
        color: #fcd34d;
        border: 1px solid rgba(251, 191, 36, 0.42);
    }
    .chip-neutral {
        background: rgba(59, 130, 246, 0.18);
        color: #bfdbfe;
        border: 1px solid rgba(96, 165, 250, 0.42);
    }

    /* Roadmap cards */
    .roadmap-card {
        background: #111b2e;
        border: 1px solid #24324d;
        border-left: 5px solid #38bdf8;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.7rem;
    }
    .roadmap-week {
        display: inline-block;
        background: rgba(56, 189, 248, 0.18);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        padding: 0.14rem 0.58rem;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 700;
        margin-right: 0.45rem;
    }
    .roadmap-priority-high {
        display: inline-block;
        background: rgba(239, 68, 68, 0.18);
        color: #fca5a5;
        padding: 0.14rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .roadmap-priority-med {
        display: inline-block;
        background: rgba(245, 158, 11, 0.18);
        color: #fcd34d;
        padding: 0.14rem 0.55rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .roadmap-body {
        margin-top: 0.45rem;
        font-size: 0.9rem;
        color: #cbd5e1;
        line-height: 1.55;
    }
    .roadmap-body b {
        color: #f1f5f9;
    }

    /* Notice / disclaimer box */
    .notice-box {
        background: rgba(14, 165, 233, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.32);
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        font-size: 0.86rem;
        color: #e0f2fe;
        margin-top: 0.9rem;
        line-height: 1.5;
    }

    /* Modern pill tabs */
    button[data-baseweb="tab"] {
        background: #111b2e !important;
        border: 1px solid #24324d !important;
        border-radius: 10px !important;
        padding: 0.48rem 0.95rem !important;
        color: #cbd5e1 !important;
        font-weight: 600 !important;
        margin-right: 0.35rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #2563eb 0%, #0284c7 100%) !important;
        border-color: #60a5fa !important;
        color: #ffffff !important;
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }
    div[data-baseweb="tab-border"] {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_datasets():
    roles_df = load_job_roles()
    skill_dict_df = load_skill_dictionary()
    return roles_df, skill_dict_df


def list_sample_resumes() -> List[Path]:
    if not SAMPLE_RESUMES_DIR.exists():
        return []
    return [
        p
        for p in sorted(SAMPLE_RESUMES_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in {".pdf", ".docx"}
    ]


def render_chips(items: List[str], css_class: str, empty_text: str = "None") -> str:
    if not items:
        return f"<span style='color:#94a3b8;font-size:0.88rem;'>{empty_text}</span>"
    chips = "".join(f"<span class='chip {css_class}'>{item}</span>" for item in items)
    return f"<div class='chip-group'>{chips}</div>"


def render_kpi_card(label: str, value: str, sub: str = "") -> str:
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"<div class='kpi-sub'>{sub}</div>"
        f"</div>"
    )


def format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def build_role_chart(results: List[RoleMatchResult], target_role_name: str, metric: str) -> go.Figure:
    sorted_res = list(reversed(results))
    roles = [r.job_role for r in sorted_res]
    if metric == "TF-IDF Cosine Similarity":
        values = [r.tfidf_cosine for r in sorted_res]
        x_title = "TF-IDF Cosine Similarity (0–1)"
        text_vals = [f"{v:.3f}" for v in values]
        x_range = [0, max(0.55, max(values, default=0.45) * 1.25)]
    else:
        values = [r.match_score for r in sorted_res]
        x_title = "Blended Match Score (%)"
        text_vals = [f"{v:.1f}%" for v in values]
        x_range = [0, 112]

    colors = ["#38bdf8" if role == target_role_name else "#3b82f6" for role in roles]
    line_colors = ["#e0f2fe" if role == target_role_name else "rgba(0,0,0,0)" for role in roles]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=roles,
            orientation="h",
            marker=dict(color=colors, line=dict(color=line_colors, width=1.4)),
            text=text_vals,
            textposition="outside",
            textfont=dict(color=CHART_TEXT, size=13, family="Inter, sans-serif"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Score: <b>%{text}</b><extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Resume Fit Across Job Roles ({metric})",
            font=dict(color=CHART_TEXT, size=17, family="Inter, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        font=dict(color=CHART_TEXT, family="Inter, sans-serif"),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color=CHART_MUTED, size=13)),
            tickfont=dict(color=CHART_MUTED, size=12),
            range=x_range,
            gridcolor=CHART_GRID,
            zerolinecolor=CHART_GRID,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=CHART_TEXT, size=13),
        ),
        height=max(360, 48 * len(roles)),
        margin=dict(l=14, r=52, t=58, b=46),
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
        hoverlabel=dict(bgcolor="#0f172a", font_color="#f8fafc", bordercolor="#38bdf8"),
    )
    return fig


def build_dark_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, color: str = "#38bdf8") -> go.Figure:
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        orientation="h",
        text=x_col,
        color_discrete_sequence=[color],
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(color=CHART_TEXT, size=12),
        cliponaxis=False,
    )
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color=CHART_TEXT, size=15), x=0.01, xanchor="left"),
        font=dict(color=CHART_TEXT, family="Inter, sans-serif"),
        xaxis=dict(
            tickfont=dict(color=CHART_MUTED, size=11),
            title_font=dict(color=CHART_MUTED, size=12),
            gridcolor=CHART_GRID,
            zerolinecolor=CHART_GRID,
        ),
        yaxis=dict(
            title="",
            tickfont=dict(color=CHART_TEXT, size=12),
        ),
        height=max(300, 34 * len(df) + 70),
        margin=dict(l=10, r=40, t=50, b=30),
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
    )
    return fig


def main() -> None:
    roles_df, skill_dict_df = get_datasets()

    # Sidebar brand header + controls
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">🎯 AI Resume Analyzer</div>
                <div class="sidebar-brand-sub">Job Match &amp; Skill-Gap Studio</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.header("01 · Resume Input")
        input_mode = st.radio(
            "Choose input source:",
            ["Upload Resume (PDF / DOCX)", "Try Anonymized Sample Resume"],
            index=0,
            key="input_mode_radio",
        )

        parsed_resume: Optional[ParsedResume] = None
        parse_error: Optional[str] = None

        if input_mode == "Upload Resume (PDF / DOCX)":
            uploaded_file = st.file_uploader(
                f"Upload PDF or DOCX (max {MAX_UPLOAD_SIZE_MB:.0f} MB)",
                type=["pdf", "docx"],
                help="Files are validated for resume structure and processed strictly in memory.",
            )
            if uploaded_file is not None:
                try:
                    parsed_resume = parse_resume(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        max_size_mb=MAX_UPLOAD_SIZE_MB,
                    )
                except ResumeValidationError as exc:
                    parse_error = str(exc)
        else:
            samples = list_sample_resumes()
            if samples:
                sample_labels = {p.name: p for p in samples}
                selected_sample_name = st.selectbox(
                    "Select a sample resume:",
                    list(sample_labels.keys()),
                )
                try:
                    parsed_resume = parse_resume_path(sample_labels[selected_sample_name])
                except ResumeValidationError as exc:
                    parse_error = str(exc)
            else:
                st.info("No sample resumes found in `sample_resumes/`.")

        st.divider()
        st.header("02 · Target Role")
        target_mode = st.radio(
            "Compare against:",
            ["Predefined Job Role", "Custom Job Description"],
            index=0,
            key="target_mode_radio",
        )

        selected_role_name = roles_df["job_role"].tolist()[0]
        custom_jd_title = "Custom Target Role"
        custom_jd_text = ""

        if target_mode == "Predefined Job Role":
            selected_role_name = st.selectbox(
                "Select target job role:",
                roles_df["job_role"].tolist(),
                index=1 if len(roles_df) > 1 else 0,
            )
        else:
            custom_jd_title = st.text_input("Job title label:", value="Custom Target Role")
            jd_upload = st.file_uploader(
                "Optional: upload JD (TXT / PDF / DOCX)",
                type=["txt", "pdf", "docx"],
                key="jd_uploader",
            )
            pasted_jd = st.text_area(
                "Or paste job description text:",
                height=140,
                placeholder="Paste required skills, responsibilities, and qualifications...",
            )
            if jd_upload is not None:
                try:
                    custom_jd_text = extract_document_text(jd_upload.name, jd_upload.getvalue())
                except ResumeValidationError as exc:
                    st.error(f"Could not read JD file: {exc}")
            elif pasted_jd.strip():
                custom_jd_text = pasted_jd.strip()

        st.divider()
        st.header("03 · Privacy & Storage")
        st.caption(
            "Uploaded resumes stay **in memory only** and are never stored permanently "
            "unless you opt in below."
        )
        allow_local_save = st.checkbox(
            "Allow saving generated reports in `reports/`",
            value=False,
        )

    # Top branded header visible on every view
    st.markdown(
        """
        <div class="brand-topbar">
            <div class="brand-logo-wrap">
                <div class="brand-icon">AI</div>
                <div>
                    <div class="brand-name">AI Resume Analyzer</div>
                    <div class="brand-tagline">Intelligent Job Recommendation &amp; Skill-Gap Guidance</div>
                </div>
            </div>
            <div class="brand-badge">● Privacy-First · In-Memory Processing</div>
        </div>
        <div class="hero-banner">
            <h1>AI Resume Analyzer &amp; Job Recommendation System</h1>
            <p>Upload a PDF or DOCX resume to extract technical skills, compare fit against verified job roles using TF-IDF &amp; cosine similarity, spot missing skills, and generate a personalized week-by-week learning roadmap.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if parse_error:
        st.error(f"Resume validation error: {parse_error}")
        st.stop()

    # Empty state onboarding
    if parsed_resume is None:
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">STEP 01</div>
                    <div class="step-title">Upload Resume</div>
                    <div class="step-desc">Drop a text-based PDF or DOCX resume in the sidebar. Random non-resume documents (invoices, guides, articles) are automatically flagged.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">STEP 02</div>
                    <div class="step-title">NLP Matching</div>
                    <div class="step-desc">Skills are extracted with symbol-safe regex (keeping C++, C#, .NET) and scored fairly using TF-IDF cosine similarity without personal bias.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">STEP 03</div>
                    <div class="step-title">Close Skill Gaps</div>
                    <div class="step-desc">View your Top 3 recommended roles, missing skills, a week-by-week learning roadmap, and export a polished PDF/Markdown/JSON report.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                render_kpi_card("Job Roles Supported", str(len(roles_df)), "Predefined roles + custom JD mode"),
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                render_kpi_card("Controlled Skills", str(len(skill_dict_df)), "Programming, ML/AI, cloud & tools"),
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                render_kpi_card("Fairness Protection", "Active", "Protected attributes excluded"),
                unsafe_allow_html=True,
            )

        st.info(
            "👈 Upload your **PDF** or **DOCX** resume in the sidebar — or select **Try Anonymized Sample Resume** to explore a live analysis."
        )

        with st.expander("Preview Supported Job Roles Dataset"):
            st.dataframe(
                roles_df[["job_role", "experience_level", "required_skills"]],
                width="stretch",
                hide_index=True,
            )

        st.markdown(
            f"<div class='notice-box'>{RESPONSIBLE_AI_DISCLAIMER}</div>",
            unsafe_allow_html=True,
        )
        st.stop()

    # Validate whether the uploaded file genuinely resembles a resume
    resume_check = validate_resume_content(parsed_resume.raw_text, page_count=parsed_resume.page_count)
    if not resume_check.is_likely_resume:
        markers_html = ""
        if resume_check.non_resume_markers:
            markers_html = (
                "<div style='margin-top:0.55rem;'><b>Flagged clues:</b> "
                + ", ".join(resume_check.non_resume_markers[:6])
                + "</div>"
            )
        st.markdown(
            f"""
            <div class="reject-card">
                <div class="reject-title">⚠️ This file does not look like a resume</div>
                <div class="reject-body">
                    <b>File:</b> {parsed_resume.filename} ({parsed_resume.page_count} page(s), {parsed_resume.word_count} words) ·
                    <b>Resume likelihood score:</b> {resume_check.confidence}%<br/>
                    {resume_check.reason}
                    {markers_html}
                    <div style="margin-top:0.65rem;color:#fecaca;">
                        Please upload an actual student or professional resume containing standard sections like
                        <b>Skills</b>, <b>Education</b>, <b>Projects</b>, or <b>Experience</b>.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        override = st.checkbox(
            "I confirm this is an unconventional resume — analyze it anyway",
            value=False,
            key=f"override_{parsed_resume.filename}_{parsed_resume.file_size_bytes}",
        )
        if not override:
            st.stop()

    # Run core NLP pipeline
    cleaned_text = clean_text(parsed_resume.raw_text, remove_personal_info=True)
    detected_sections = detect_sections(parsed_resume.raw_text)
    skill_result = extract_skills(cleaned_text, dictionary_df=skill_dict_df, already_cleaned=True)
    role_matches = match_resume_to_roles(parsed_resume.raw_text, skill_result.skills_found, roles_df=roles_df)
    top_roles = recommend_top_roles(role_matches, top_n=3)

    if target_mode == "Custom Job Description" and custom_jd_text.strip():
        target_match = match_custom_job_description(
            parsed_resume.raw_text,
            skill_result.skills_found,
            custom_jd_text=custom_jd_text,
            jd_title=custom_jd_title,
            skill_dict_df=skill_dict_df,
        )
    else:
        if target_mode == "Custom Job Description" and not custom_jd_text.strip():
            st.warning(
                f"No custom job description provided yet. Showing analysis for **{selected_role_name}** instead."
            )
        target_match = next(
            (r for r in role_matches if r.job_role == selected_role_name),
            role_matches[0],
        )

    gap_analysis = generate_skill_gap_and_roadmap(
        role_match=target_match,
        resume_weak_skills=skill_result.weak_signal_skills,
        detected_sections=detected_sections,
        raw_resume_word_count=parsed_resume.word_count,
        dictionary_df=skill_dict_df,
    )

    # Uploaded Resume Metadata Strip
    st.markdown(
        f"""
        <div class="resume-strip">
            <strong>✓ Valid Resume Loaded:</strong> <code>{parsed_resume.filename}</code> &nbsp;|&nbsp;
            <strong>Type:</strong> {parsed_resume.file_type} &nbsp;|&nbsp;
            <strong>Size:</strong> {format_bytes(parsed_resume.file_size_bytes)} &nbsp;|&nbsp;
            <strong>Pages:</strong> {parsed_resume.page_count} &nbsp;|&nbsp;
            <strong>Words:</strong> {parsed_resume.word_count} &nbsp;|&nbsp;
            <strong>Confidence:</strong> {resume_check.confidence}%
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            render_kpi_card("Target Role Match", f"{target_match.match_score:.1f}%", target_match.job_role),
            unsafe_allow_html=True,
        )
    with k2:
        best_role = top_roles[0]
        st.markdown(
            render_kpi_card("Best Recommended Role", f"{best_role.match_score:.1f}%", best_role.job_role),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            render_kpi_card(
                "Skills Detected",
                str(len(skill_result.skills_found)),
                f"Out of {skill_result.total_dictionary_skills} tracked skills",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card(
                "Missing Required Skills",
                str(len(gap_analysis.missing_required_skills)),
                f"~{gap_analysis.estimated_total_weeks} wk roadmap estimate",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    tab_overview, tab_skills, tab_gaps, tab_report, tab_dataset, tab_about = st.tabs(
        [
            "📊 Overview & Matches",
            "🧩 Skills & Sections",
            "🗺️ Skill Gaps & Roadmap",
            "📥 Download Report",
            "💼 Job Roles Explorer",
            "🛡️ Responsible AI",
        ]
    )

    # TAB 1: Overview & Recommendations
    with tab_overview:
        st.subheader("Top 3 Recommended Job Roles")
        rec_cols = st.columns(len(top_roles))
        medals = ["🥇 #1 Best Fit", "🥈 #2 Strong Fit", "🥉 #3 Good Fit"]
        for idx, (col, role) in enumerate(zip(rec_cols, top_roles)):
            card_cls = "role-card role-card-top" if idx == 0 else "role-card"
            with col:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="role-rank">{medals[idx]}</div>
                        <div class="role-title">{role.job_role}</div>
                        <div class="role-score">{role.match_score:.1f}%</div>
                        <div class="role-meta">
                            Required skills: <b>{len(role.matched_required)}/{len(role.required_skills)}</b> ({role.required_skill_coverage:.0f}%)<br/>
                            TF-IDF cosine: <b>{role.tfidf_cosine:.3f}</b><br/>
                            Level: {role.experience_level}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
        chart_metric = st.radio(
            "Chart metric:",
            ["Blended Match Score (%)", "TF-IDF Cosine Similarity"],
            horizontal=True,
            key="chart_metric_radio",
        )
        chart_fig = build_role_chart(role_matches, target_match.job_role, chart_metric)
        st.markdown("<div class='chart-shell'>", unsafe_allow_html=True)
        st.plotly_chart(chart_fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("View Full Ranking Table"):
            st.dataframe(results_to_dataframe(role_matches), width="stretch", hide_index=True)

        st.markdown(
            f"<div class='notice-box'>{RESPONSIBLE_AI_DISCLAIMER}</div>",
            unsafe_allow_html=True,
        )

    # TAB 2: Extracted Skills & Sections
    with tab_skills:
        left, right = st.columns([1.2, 1])
        with left:
            st.subheader("Technical Skills Grouped by Category")
            if skill_result.skills_by_category:
                for cat, skills in sorted(skill_result.skills_by_category.items()):
                    st.markdown(f"**{cat}** ({len(skills)})")
                    st.markdown(render_chips(skills, "chip-neutral"), unsafe_allow_html=True)
            else:
                st.warning("No skills from the controlled dictionary were detected in this resume.")

        with right:
            st.subheader("Skill Distribution")
            if skill_result.skills_by_category:
                cat_df = pd.DataFrame(
                    [
                        {"Category": cat, "Count": len(skills)}
                        for cat, skills in skill_result.skills_by_category.items()
                    ]
                ).sort_values("Count", ascending=True)
                pie_fig = build_dark_bar_chart(
                    cat_df, "Count", "Category", "Detected Skills per Category", color="#38bdf8"
                )
                st.markdown("<div class='chart-shell'>", unsafe_allow_html=True)
                st.plotly_chart(pie_fig, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

        if not skill_result.details_df.empty:
            with st.expander("Skill Mentions & Signal Strength Table"):
                st.dataframe(skill_result.details_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Detected Resume Sections")
        if detected_sections:
            sec_cols = st.columns(2)
            for idx, (sec_name, sec_body) in enumerate(detected_sections.items()):
                with sec_cols[idx % 2]:
                    with st.expander(f"{sec_name} ({len(sec_body.split())} words)", expanded=idx < 2):
                        st.text(sec_body)
        else:
            st.info(
                "No standard section headings (Skills, Education, Projects, Experience) were "
                "automatically detected. Consider adding clear headings to improve readability."
            )

        with st.expander("Inspect Cleaned & Privacy-Filtered Text (Technical Symbols Preserved)"):
            st.caption(
                "Personal attributes and contact details are stripped; technical symbols like "
                "`C++`, `C#`, `.NET`, `Node.js`, and `scikit-learn` are preserved."
            )
            st.text_area("Normalized text", value=cleaned_text, height=180, disabled=True)

    # TAB 3: Skill Gaps & Roadmap
    with tab_gaps:
        st.subheader(f"Skill-Gap Analysis: {target_match.job_role}")
        st.caption(target_match.description)

        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(f"**Skills Found ({len(gap_analysis.skills_found_for_role)})**")
            st.markdown(
                render_chips(gap_analysis.skills_found_for_role, "chip-found", "None matched yet"),
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(f"**Missing Required Skills ({len(gap_analysis.missing_required_skills)})**")
            st.markdown(
                render_chips(gap_analysis.missing_required_skills, "chip-missing", "All required covered!"),
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(f"**Missing Preferred Skills ({len(gap_analysis.missing_preferred_skills)})**")
            st.markdown(
                render_chips(gap_analysis.missing_preferred_skills, "chip-pref", "None"),
                unsafe_allow_html=True,
            )

        if gap_analysis.weak_signal_skills:
            st.info(
                "**Skills mentioned only once:** "
                + ", ".join(gap_analysis.weak_signal_skills)
                + ". Consider showcasing these inside project bullet points for stronger evidence."
            )

        st.divider()
        st.subheader(f"Suggested Learning Roadmap (~{gap_analysis.estimated_total_weeks} week estimate)")
        if gap_analysis.roadmap:
            for step in gap_analysis.roadmap:
                priority_cls = "roadmap-priority-high" if "High" in step.priority else "roadmap-priority-med"
                st.markdown(
                    f"""
                    <div class="roadmap-card">
                        <div>
                            <span class="roadmap-week">{step.week_label}</span>
                            <b style="font-size:1.04rem;color:#f8fafc;">{step.skill}</b>
                            <span class="{priority_cls}" style="margin-left:0.45rem;">{step.priority}</span>
                            <span style="font-size:0.8rem;color:#94a3b8;margin-left:0.45rem;">
                                {step.category} &middot; {step.difficulty}
                            </span>
                        </div>
                        <div class="roadmap-body">
                            <b>Focus:</b> {step.topic}<br/>
                            <b>Resource hint:</b> {step.resource_hint}<br/>
                            <b>Practice task:</b> {step.practice_task}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success(
                "You already cover the listed required skills for this role! Focus on deepening "
                "real-world projects and quantifying impact in your resume."
            )

        st.divider()
        st.subheader("Resume Improvement Suggestions")
        for tip in gap_analysis.suggestions:
            st.markdown(f"- {tip}")

    # TAB 4: Download Report
    with tab_report:
        st.subheader("Downloadable Analysis Report")
        safe_stem = Path(parsed_resume.filename).stem.replace(" ", "_")
        timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M")

        md_report = build_text_report(
            filename=parsed_resume.filename,
            target_match=target_match,
            top_roles=top_roles,
            skills_by_category=skill_result.skills_by_category,
            gap=gap_analysis,
        )
        json_report = build_json_report(
            filename=parsed_resume.filename,
            target_match=target_match,
            all_matches=role_matches,
            skills_by_category=skill_result.skills_by_category,
            gap=gap_analysis,
        )
        pdf_bytes = build_pdf_report(
            filename=parsed_resume.filename,
            target_match=target_match,
            top_roles=top_roles,
            skills_by_category=skill_result.skills_by_category,
            gap=gap_analysis,
        )

        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"{safe_stem}_analysis_{timestamp_tag}.pdf",
                mime="application/pdf",
                width="stretch",
                type="primary",
            )
        with d2:
            st.download_button(
                label="Download Markdown / TXT",
                data=md_report.encode("utf-8"),
                file_name=f"{safe_stem}_analysis_{timestamp_tag}.md",
                mime="text/markdown",
                width="stretch",
            )
        with d3:
            st.download_button(
                label="Download JSON Data",
                data=json_report.encode("utf-8"),
                file_name=f"{safe_stem}_analysis_{timestamp_tag}.json",
                mime="application/json",
                width="stretch",
            )

        if allow_local_save:
            if st.button("Save PDF Report Locally in `reports/`"):
                saved_path = save_report_locally(
                    pdf_bytes, REPORTS_DIR / f"{safe_stem}_analysis_{timestamp_tag}.pdf"
                )
                st.success(f"Saved report locally to `{saved_path.relative_to(PROJECT_ROOT)}`.")
        else:
            st.caption(
                "Tip: enable the privacy permission checkbox in the sidebar to save a copy inside `reports/`."
            )

        st.divider()
        with st.expander("Preview Report Contents", expanded=True):
            st.markdown(md_report)

    # TAB 5: Job Roles Explorer
    with tab_dataset:
        st.subheader("Job Roles & Required Skills Explorer")
        st.dataframe(roles_df, width="stretch", hide_index=True)

        skill_freq: Dict[str, int] = {}
        for req_cell in roles_df["required_skills"]:
            for sk in [s.strip() for s in str(req_cell).split(";") if s.strip()]:
                skill_freq[sk] = skill_freq.get(sk, 0) + 1
        freq_df = (
            pd.DataFrame([{"Skill": k, "Roles Requiring Skill": v} for k, v in skill_freq.items()])
            .sort_values(["Roles Requiring Skill", "Skill"], ascending=[False, True])
            .head(15)
            .sort_values("Roles Requiring Skill", ascending=True)
        )
        fig_demand = build_dark_bar_chart(
            freq_df,
            "Roles Requiring Skill",
            "Skill",
            "Top Required Skills Across Predefined Job Roles",
            color="#60a5fa",
        )
        st.markdown("<div class='chart-shell'>", unsafe_allow_html=True)
        st.plotly_chart(fig_demand, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        st.divider()
        st.subheader(f"Controlled Skill Dictionary ({len(skill_dict_df)} skills)")
        search_q = st.text_input("Filter skills by name or category:", placeholder="e.g. Python, ML, Cloud...")
        filtered_dict = skill_dict_df
        if search_q.strip():
            q = search_q.strip().lower()
            filtered_dict = skill_dict_df[
                skill_dict_df["skill"].str.lower().str.contains(q, na=False)
                | skill_dict_df["category"].str.lower().str.contains(q, na=False)
                | skill_dict_df["aliases"].str.lower().str.contains(q, na=False)
            ]
        st.dataframe(
            filtered_dict[["skill", "category", "difficulty", "est_weeks", "learning_topic"]],
            width="stretch",
            hide_index=True,
        )

    # TAB 6: Responsible AI & Methodology
    with tab_about:
        st.subheader("How Match Scores Are Calculated")
        st.markdown(
            f"""
            The analyzer follows a transparent, explainable NLP pipeline:

            1. **Resume Validation & Parsing (`resume_parser.py`)** — Validates `.pdf` / `.docx` files in memory, extracts text, and checks whether the document actually resembles a resume (flagging invoices, guides, textbooks, etc.).
            2. **Cleaning & Fairness Filtering (`text_cleaner.py`)** — Converts text to lowercase, strips protected personal attributes and contact details, removes noisy punctuation, and preserves technical symbols such as `C++`, `C#`, `.NET`, `Node.js`, and `scikit-learn`.
            3. **Skill Extraction (`skill_extractor.py`)** — Matches cleaned text against the controlled dictionary (`data/skill_dictionary.csv`) using boundary-aware regular expressions and groups detected skills by category.
            4. **TF-IDF & Cosine Similarity (`job_matcher.py`)** — Vectorizes resume and role documents using unigrams + bigrams with `TfidfVectorizer` and computes cosine similarity.
            5. **Blended Match Score Formula** — Combines skill overlap and semantic text similarity transparently:
               - **{int(WEIGHT_REQUIRED_SKILLS * 100)}%** Required skills coverage
               - **{int(WEIGHT_PREFERRED_SKILLS * 100)}%** Preferred skills coverage
               - **{int(WEIGHT_TFIDF_COSINE * 100)}%** Normalized TF-IDF cosine similarity (raw cosine is also displayed)
            6. **Skill-Gap & Roadmap (`roadmap_generator.py`)** — Prioritizes missing required skills first, followed by top preferred skills, generating a week-by-week learning roadmap.
            """
        )

        st.subheader("Responsible AI Principles")
        st.markdown(
            """
            - **Guidance, not hiring decisions:** This tool helps students reflect on resumes; it does not approve or reject candidates.
            - **Protected attributes excluded:** Gender, age, religion, nationality, photograph, marital status, and disability are never scored and are stripped before vector matching.
            - **Job-related focus only:** Evaluates technical skills, education, projects, and relevant experience.
            - **Transparent estimates:** Match scores are heuristic/NLP estimates, not recruiter verdicts.
            - **Privacy protection:** Uploaded resumes are processed in memory and not stored permanently unless you opt in.
            - **Fair interpretation:** Missing keywords do not always mean missing ability.
            """
        )

        st.subheader("Known Limitations & Future Extensions")
        st.markdown(
            """
            - **Keyword matching limits:** May miss phrasing variants or synonyms not listed in `data/skill_dictionary.csv`.
            - **Scanned PDFs:** Image-only resumes require OCR before text can be extracted.
            - **Next-level upgrades:** Add spaCy NER, Sentence Transformers semantic embeddings, FastAPI backend, Docker containerization, or optional LLM feedback (Gemini / Groq / OpenAI).
            """
        )


if __name__ == "__main__":
    main()
