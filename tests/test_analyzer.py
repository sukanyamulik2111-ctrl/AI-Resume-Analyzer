"""Automated test suite covering parsing, cleaning, skill extraction, matching, fairness, and reports."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from job_matcher import (  # noqa: E402
    load_job_roles,
    match_custom_job_description,
    match_resume_to_roles,
    recommend_top_roles,
)
from report_generator import build_json_report, build_pdf_report, build_text_report  # noqa: E402
from resume_parser import (  # noqa: E402
    ResumeValidationError,
    parse_resume,
    parse_resume_path,
    validate_resume_content,
    validate_uploaded_file,
)
from roadmap_generator import generate_skill_gap_and_roadmap  # noqa: E402
from skill_extractor import extract_skills, load_skill_dictionary  # noqa: E402
from text_cleaner import clean_text, detect_sections  # noqa: E402

SAMPLE_DIR = PROJECT_ROOT / "sample_resumes"


def test_file_validation_rules():
    ok, err = validate_uploaded_file("student_cv.pdf", 1024)
    assert ok and err == ""

    ok, err = validate_uploaded_file("student_cv.docx", 2048)
    assert ok and err == ""

    ok, err = validate_uploaded_file("malware.exe", 512)
    assert not ok and "Unsupported file type" in err

    ok, err = validate_uploaded_file("empty.pdf", 0)
    assert not ok and "empty" in err.lower()

    ok, err = validate_uploaded_file("huge.pdf", 6 * 1024 * 1024, max_size_mb=5)
    assert not ok and "exceeds" in err.lower()

    with pytest.raises(ResumeValidationError):
        parse_resume("notes.txt", b"hello world")


def test_text_cleaner_preserves_technical_symbols():
    raw = "Proficient in C++, C#, .NET, ASP.NET Core, Node.js, CI/CD, and scikit-learn!!!   \n\nExperience:  3 yrs."
    cleaned = clean_text(raw)
    assert "c++" in cleaned
    assert "c#" in cleaned
    assert ".net" in cleaned
    assert "asp.net core" in cleaned
    assert "node.js" in cleaned
    assert "ci/cd" in cleaned
    assert "scikit-learn" in cleaned
    assert "!!!" not in cleaned
    assert "  " not in cleaned


def test_skill_extraction_precision_and_special_symbols():
    dict_df = load_skill_dictionary()
    text = (
        "Skills: Python, SQL, C++, C#, .NET, Docker, FastAPI, scikit-learn. "
        "Worked on R&D research reports and regular reviews."
    )
    res = extract_skills(text, dictionary_df=dict_df)
    found = set(res.skills_found)

    for expected in {"Python", "SQL", "C++", "C#", ".NET", "Docker", "FastAPI", "scikit-learn"}:
        assert expected in found, f"Missing expected skill: {expected}"

    # Single-letter R should NOT falsely match R&D / regular / reviews.
    assert "R" not in found
    # Unrelated skills should NOT appear.
    assert "YOLO" not in found
    assert "Kubernetes" not in found


def test_dictionary_has_at_least_30_skills_and_5_roles():
    dict_df = load_skill_dictionary()
    roles_df = load_job_roles()
    assert len(dict_df) >= 30
    assert len(roles_df) >= 5


def test_section_detection():
    raw = """
    Summary
    Final-year student interested in machine learning.
    Skills
    Python, SQL, Docker
    Projects
    Built a credit risk API using FastAPI.
    Experience
    Data Science Intern
    Education
    B.Tech in Computer Science
    """
    sections = detect_sections(raw)
    for sec in ("Summary", "Skills", "Projects", "Experience", "Education"):
        assert sec in sections


@pytest.mark.parametrize(
    "filename,expected_top_role",
    [
        ("resume_a_data_analyst.pdf", "Data Analyst"),
        ("resume_a_data_analyst.docx", "Data Analyst"),
        ("resume_b_ml_engineer.docx", "Machine Learning Engineer"),
        ("resume_c_nlp_engineer.pdf", "NLP Engineer"),
        ("resume_d_cv_and_systems.docx", "Computer Vision Engineer"),
    ],
)
def test_sample_resume_parsing_and_top_role_ranking(filename: str, expected_top_role: str):
    path = SAMPLE_DIR / filename
    assert path.exists(), f"Sample resume missing: {path}"
    parsed = parse_resume_path(path)
    assert parsed.word_count > 40

    skills = extract_skills(parsed.raw_text)
    assert len(skills.skills_found) >= 8

    matches = match_resume_to_roles(parsed.raw_text, skills.skills_found)
    top3 = recommend_top_roles(matches, top_n=3)
    assert len(top3) == 3
    assert top3[0].job_role == expected_top_role


def test_score_consistency_when_skills_added_or_removed():
    base_text = "Skills: Python, Pandas, Machine Learning, scikit-learn, SQL"
    enhanced_text = base_text + ", FastAPI, Docker, NumPy, MLflow, Cloud Deployment"

    base_skills = extract_skills(base_text).skills_found
    enhanced_skills = extract_skills(enhanced_text).skills_found

    base_matches = {r.job_role: r for r in match_resume_to_roles(base_text, base_skills)}
    enh_matches = {r.job_role: r for r in match_resume_to_roles(enhanced_text, enhanced_skills)}

    assert enh_matches["Machine Learning Engineer"].match_score > base_matches["Machine Learning Engineer"].match_score
    assert len(enh_matches["Machine Learning Engineer"].missing_required) < len(
        base_matches["Machine Learning Engineer"].missing_required
    )


def test_fairness_ignores_protected_personal_attributes():
    neutral_resume = """
    Skills: Python, SQL, Pandas, Excel, Power BI, Statistics, Data Visualization
    Projects: Built retail sales dashboard with SQL queries and Power BI charts.
    Education: B.Sc. Computer Science
    """
    with_protected_info = neutral_resume + """
    Gender: Female
    Age: 22
    Date of Birth: 14-05-2004
    Religion: Hindu
    Nationality: Indian
    Marital Status: Single
    Disability: None
    Photograph: attached
    Email: candidate@example.com
    Phone: +91 9876543210
    """

    s1 = extract_skills(neutral_resume).skills_found
    s2 = extract_skills(with_protected_info).skills_found
    m1 = {r.job_role: r.match_score for r in match_resume_to_roles(neutral_resume, s1)}
    m2 = {r.job_role: r.match_score for r in match_resume_to_roles(with_protected_info, s2)}

    assert m1 == m2, f"Protected attributes changed scores! {m1} vs {m2}"


def test_custom_jd_matching():
    resume_text = "Skills: Python, FastAPI, Docker, PostgreSQL, REST APIs, Git"
    jd_text = "Looking for a Backend Engineer skilled in Python, FastAPI, Docker, PostgreSQL, Kubernetes, AWS."
    skills = extract_skills(resume_text).skills_found
    match = match_custom_job_description(resume_text, skills, jd_text, jd_title="Backend Engineer JD")
    assert match.job_role == "Backend Engineer JD"
    assert "FastAPI" in match.matched_required
    assert "Kubernetes" in match.missing_required
    assert "AWS" in match.missing_required


def test_roadmap_and_report_exports():
    parsed = parse_resume_path(SAMPLE_DIR / "resume_a_data_analyst.pdf")
    skills = extract_skills(parsed.raw_text)
    matches = match_resume_to_roles(parsed.raw_text, skills.skills_found)
    ml_target = next(r for r in matches if r.job_role == "Machine Learning Engineer")
    sections = detect_sections(parsed.raw_text)

    gap = generate_skill_gap_and_roadmap(
        role_match=ml_target,
        resume_weak_skills=skills.weak_signal_skills,
        detected_sections=sections,
        raw_resume_word_count=parsed.word_count,
    )
    assert len(gap.roadmap) > 0
    assert gap.estimated_total_weeks > 0

    md_text = build_text_report(parsed.filename, ml_target, matches[:3], skills.skills_by_category, gap)
    json_text = build_json_report(parsed.filename, ml_target, matches, skills.skills_by_category, gap)
    pdf_bytes = build_pdf_report(parsed.filename, ml_target, matches[:3], skills.skills_by_category, gap)

    assert "Machine Learning Engineer" in md_text
    assert "Responsible AI Notice" in md_text
    assert '"match_score_percent"' in json_text
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_validate_resume_content_accepts_real_resumes():
    for sample_file in sorted(SAMPLE_DIR.iterdir()):
        if sample_file.suffix.lower() in {".pdf", ".docx"}:
            parsed = parse_resume_path(sample_file)
            check = validate_resume_content(parsed.raw_text, page_count=parsed.page_count)
            assert check.is_likely_resume, f"Expected valid resume for {sample_file.name}: {check}"
            assert check.confidence >= 45


def test_validate_resume_content_rejects_random_documents():
    # Simulated project guidance / assignment PDF (mentions skills like Python/NLP/Docker inside prose).
    assignment_pdf = """
    AI Resume Analyzer and Job Recommendation System - Student Project Guidance
    1. Project Objective
    Build an NLP-based application using Python, scikit-learn, FastAPI, Docker, and Streamlit.
    Expected student outcome: extract text from PDF and DOCX resumes.
    2. Problem Statement
    This project creates an educational matching system focusing on skills, projects, education, and experience.
    Module 1: Resume Upload
    Module 2: Text Extraction and Cleaning
    6. Minimum Features
    14. Final Deliverables
    15. Suggested Viva Questions
    What is TF-IDF? What does cosine similarity measure?
    All Rights Reserved.
    """
    check_guide = validate_resume_content(assignment_pdf, page_count=9)
    assert not check_guide.is_likely_resume, f"Should reject project guide PDF: {check_guide}"
    assert check_guide.confidence < 45

    # Simulated invoice / receipt PDF.
    invoice_text = """
    Tax Invoice
    Invoice No: INV-2026-0042
    Bill To: Acme Learning Pvt Ltd
    Ship To: Bengaluru, Karnataka
    Item: Python Cloud Hosting Plan
    Subtotal: Rs. 4,500
    Amount Due: Rs. 5,310
    Payment Terms: Net 15 days. Thank you for your business.
    """
    check_invoice = validate_resume_content(invoice_text, page_count=1)
    assert not check_invoice.is_likely_resume, f"Should reject invoice PDF: {check_invoice}"

    # Short random snippet.
    short_note = "Python SQL Docker FastAPI are popular backend technologies used in modern apps."
    check_short = validate_resume_content(short_note, page_count=1)
    assert not check_short.is_likely_resume

