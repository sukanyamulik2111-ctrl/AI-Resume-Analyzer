"""Generate anonymized sample PDF and DOCX resumes for demos and testing.

All personal information (names, phones, emails, photos, demographic attributes)
is removed or replaced with neutral placeholders in line with Responsible AI rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from docx import Document
from docx.shared import Pt
from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "sample_resumes"

SAMPLE_RESUMES: List[Tuple[str, str, List[Tuple[str, List[str]]]]] = [
    (
        "resume_a_data_analyst",
        "CANDIDATE A (ANONYMIZED) - ASPIRING DATA ANALYST",
        [
            (
                "Summary",
                [
                    "Final-year student focused on data analysis, business intelligence dashboards, and statistical reporting.",
                    "Experienced in cleaning structured datasets, writing SQL queries, and communicating insights with clear visuals.",
                ],
            ),
            (
                "Skills",
                [
                    "Python, SQL, Microsoft Excel, Pivot Tables, Pandas, NumPy, Power BI, Tableau, Data Visualization, Statistics, EDA, Data Cleaning, Matplotlib, Plotly, ETL",
                ],
            ),
            (
                "Projects",
                [
                    "Retail Sales Analytics Dashboard: Cleaned 120,000 rows using Python and Pandas, performed exploratory data analysis (EDA), and built an interactive Power BI dashboard tracking KPIs and cohort retention.",
                    "Customer Churn Analysis: Used SQL window functions, CTEs, and statistical hypothesis testing in Python to identify top churn drivers and presented recommendations with Plotly charts.",
                    "Monthly KPI Automation: Automated spreadsheet reporting with Excel PivotTables, formulas, and lightweight ETL scripts, cutting manual reporting time by 60%.",
                ],
            ),
            (
                "Experience",
                [
                    "Data Analytics Intern (Summer 2025): Built recurring SQL and Tableau reports for marketing campaigns, tracked A/B testing metrics, and maintained clean data tables.",
                ],
            ),
            (
                "Education",
                [
                    "B.Sc. in Computer Science and Data Analytics (2022 - 2026) | Coursework: Probability, Statistics, Relational Databases, Data Mining",
                ],
            ),
        ],
    ),
    (
        "resume_b_ml_engineer",
        "CANDIDATE B (ANONYMIZED) - MACHINE LEARNING ENGINEER",
        [
            (
                "Summary",
                [
                    "Engineering graduate focused on training, evaluating, and deploying supervised machine learning models into reliable APIs and containerized workflows.",
                ],
            ),
            (
                "Skills",
                [
                    "Python, Machine Learning, scikit-learn, FastAPI, Docker, SQL, Pandas, NumPy, MLflow, Git, REST APIs, Feature Engineering, Model Evaluation, CI/CD, AWS, Cloud Deployment",
                ],
            ),
            (
                "Projects",
                [
                    "End-to-End Credit Risk API: Engineered features in Pandas and NumPy, trained gradient boosting models in scikit-learn with cross-validation and ROC-AUC evaluation, and deployed inference with FastAPI and Docker.",
                    "Reproducible MLOps Pipeline: Tracked experiments, hyperparameters, and model artifacts with MLflow and automated unit testing via GitHub Actions CI/CD pipelines.",
                    "Demand Forecasting Service: Built batch prediction workflows reading from SQL databases and serving forecasts on AWS cloud infrastructure.",
                ],
            ),
            (
                "Experience",
                [
                    "Machine Learning Intern (2025): Improved model evaluation workflows, reduced inference latency by 35% in FastAPI microservices, and collaborated via Git pull requests.",
                ],
            ),
            (
                "Education",
                [
                    "B.Tech in Artificial Intelligence and Data Science (2021 - 2025) | Coursework: Machine Learning, Linear Algebra, Software Engineering",
                ],
            ),
        ],
    ),
    (
        "resume_c_nlp_engineer",
        "CANDIDATE C (ANONYMIZED) - NLP & LLM ENGINEER",
        [
            (
                "Summary",
                [
                    "Graduate researcher specializing in natural language processing, transformer fine-tuning, semantic search, and text preprocessing pipelines.",
                ],
            ),
            (
                "Skills",
                [
                    "Python, NLP, Natural Language Processing, Transformers, Hugging Face, Deep Learning, PyTorch, scikit-learn, Text Preprocessing, spaCy, NLTK, Embeddings, RAG, LLM, Pandas, NumPy",
                ],
            ),
            (
                "Projects",
                [
                    "Academic Paper Semantic Search: Built dense text embeddings using Sentence Transformers and Hugging Face models, enabling fast topic retrieval across 25,000 abstracts.",
                    "Multi-Class Ticket Classification: Fine-tuned BERT with PyTorch and Hugging Face Trainer API; implemented custom text cleaning, tokenization, and lemmatization with spaCy and NLTK.",
                    "Course FAQ RAG Assistant: Designed a retrieval-augmented generation (RAG) prototype combining chunking, LLM grounding, and scikit-learn baseline comparison.",
                ],
            ),
            (
                "Experience",
                [
                    "NLP Research Assistant (2024 - 2025): Developed named entity recognition (NER) datasets in spaCy, evaluated transformer checkpoints, and documented reproducible experiments.",
                ],
            ),
            (
                "Education",
                [
                    "M.Sc. in Computational Linguistics / AI (2023 - 2025) | Coursework: Deep Learning, Natural Language Processing, Information Retrieval",
                ],
            ),
        ],
    ),
    (
        "resume_d_cv_and_systems",
        "CANDIDATE D (ANONYMIZED) - COMPUTER VISION & C++ DEVELOPER",
        [
            (
                "Summary",
                [
                    "Robotics and computer vision enthusiast experienced in real-time object detection, image processing, and performance-critical C++ and Python pipelines.",
                ],
            ),
            (
                "Skills",
                [
                    "Python, C++, OpenCV, CNN, YOLO, YOLOv8, Deep Learning, PyTorch, TensorFlow, NumPy, Image Processing, Docker, Git, Model Evaluation, C#, .NET",
                ],
            ),
            (
                "Projects",
                [
                    "Real-Time Safety Helmet Detection: Annotated 6,000 images, trained a YOLOv8 object detection model in PyTorch, and deployed video stream processing with OpenCV and Docker.",
                    "Defect Classification Pipeline: Built convolutional neural network (CNN) baselines with transfer learning in TensorFlow and optimized image preprocessing filters in C++.",
                    "Desktop Inspection Utility: Maintained a companion calibration dashboard written in C# and .NET for camera diagnostics.",
                ],
            ),
            (
                "Education",
                [
                    "B.Tech in Computer Engineering (2022 - 2026) | Coursework: Computer Vision, Deep Learning, Data Structures, Systems Programming",
                ],
            ),
        ],
    ),
]


def _write_pdf(output_path: Path, title: str, sections: List[Tuple[str, List[str]]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(11, 79, 156)
    pdf.multi_cell(0, 7, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(
        0,
        5,
        "Personal identifiers removed for Responsible AI demonstration.",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    for heading, bullets in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 6.5, heading.upper(), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(191, 219, 254)
        pdf.line(pdf.get_x(), pdf.get_y(), 196, pdf.get_y())
        pdf.ln(1.5)

        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30, 41, 59)
        for line in bullets:
            pdf.multi_cell(0, 5.5, f"- {line}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2.5)

    pdf.output(str(output_path))


def _write_docx(output_path: Path, title: str, sections: List[Tuple[str, List[str]]]) -> None:
    doc = Document()
    heading = doc.add_heading(title, level=1)
    for run in heading.runs:
        run.font.size = Pt(14)

    note = doc.add_paragraph("Personal identifiers removed for Responsible AI demonstration.")
    for run in note.runs:
        run.italic = True
        run.font.size = Pt(9)

    for sec_title, bullets in sections:
        doc.add_heading(sec_title, level=2)
        for line in bullets:
            doc.add_paragraph(line, style="List Bullet")

    doc.save(str(output_path))


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for stem, title, sections in SAMPLE_RESUMES:
        if stem in {"resume_a_data_analyst", "resume_c_nlp_engineer"}:
            _write_pdf(SAMPLE_DIR / f"{stem}.pdf", title, sections)
        else:
            _write_docx(SAMPLE_DIR / f"{stem}.docx", title, sections)
    # Also export Resume A as DOCX so both PDF and DOCX variants can be compared.
    stem, title, sections = SAMPLE_RESUMES[0]
    _write_docx(SAMPLE_DIR / f"{stem}.docx", title, sections)
    print(f"Generated sample resumes in {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
