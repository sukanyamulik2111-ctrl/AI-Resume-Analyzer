"""Job-role matching and recommendation using TF-IDF vectors and cosine similarity.

Evaluates only job-related text after stripping protected personal attributes.
Exposes both raw TF-IDF cosine similarity and a transparent blended match score
percentage so students clearly understand how rankings are produced.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skill_extractor import extract_skills
from text_cleaner import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_JOB_ROLES_PATH = PROJECT_ROOT / "data" / "job_roles.csv"

# Token pattern that keeps important tech tokens (C++, C#, .NET, Node.js, CI/CD, scikit-learn).
TECH_TOKEN_PATTERN = r"(?u)(?:c\+\+|c#|\.net|asp\.net|node\.js|react\.js|ci/cd|a/b|html/css|scikit-learn|\b[a-z0-9][a-z0-9_+-]*\b)"

# Scoring weights (transparent and documented in UI + README).
WEIGHT_REQUIRED_SKILLS = 0.55
WEIGHT_PREFERRED_SKILLS = 0.15
WEIGHT_TFIDF_COSINE = 0.30


@dataclass
class RoleMatchResult:
    """Match result for a single job role."""

    job_role: str
    description: str
    experience_level: str
    match_score: float
    tfidf_cosine: float
    required_skill_coverage: float
    preferred_skill_coverage: float
    required_skills: List[str]
    preferred_skills: List[str]
    matched_required: List[str]
    missing_required: List[str]
    matched_preferred: List[str]
    missing_preferred: List[str]


def _split_skills(cell: str) -> List[str]:
    if pd.isna(cell) or not str(cell).strip():
        return []
    return [s.strip() for s in str(cell).split(";") if s.strip()]


def load_job_roles(path: str | Path = DEFAULT_JOB_ROLES_PATH) -> pd.DataFrame:
    """Load the manually verified job roles CSV dataset."""
    df = pd.read_csv(path)
    required_cols = {"job_role", "description", "required_skills"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Job roles dataset missing required columns: {sorted(missing)}")

    if "preferred_skills" not in df.columns:
        df["preferred_skills"] = ""
    if "experience_level" not in df.columns:
        df["experience_level"] = "Entry / Junior"
    return df


def _build_role_document(row: pd.Series) -> str:
    """Combine role title, description, required skills, and preferred skills."""
    parts = [
        str(row["job_role"]),
        str(row["description"]),
        " ".join(_split_skills(row["required_skills"])),
        " ".join(_split_skills(row["preferred_skills"])),
    ]
    return clean_text(" ".join(parts), remove_personal_info=False)


def _compute_tfidf_scores(resume_clean: str, role_docs: Sequence[str]) -> List[float]:
    """Compute cosine similarity between a cleaned resume and role documents."""
    corpus = [resume_clean] + list(role_docs)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=TECH_TOKEN_PATTERN,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    return [float(max(0.0, min(1.0, score))) for score in similarities]


def _normalize_tfidf(raw_cosine: float) -> float:
    """Rescale sparse short-vs-long TF-IDF cosine into [0, 1] for intuitive blending."""
    return min(raw_cosine / 0.45, 1.0)


def match_resume_to_roles(
    resume_text: str,
    extracted_skills: Sequence[str],
    roles_df: Optional[pd.DataFrame] = None,
) -> List[RoleMatchResult]:
    """Rank all job roles against the resume using TF-IDF cosine similarity + skill overlap."""
    if roles_df is None:
        roles_df = load_job_roles()

    resume_clean = clean_text(resume_text, remove_personal_info=True)
    # Include canonical extracted skills explicitly so synonym matches align cleanly with role tags.
    resume_match_doc = f"{resume_clean} {' '.join(clean_text(s) for s in extracted_skills)}".strip()

    role_docs = [_build_role_document(row) for _, row in roles_df.iterrows()]
    tfidf_scores = _compute_tfidf_scores(resume_match_doc, role_docs)

    extracted_set_lower = {s.lower() for s in extracted_skills}
    results: List[RoleMatchResult] = []

    for (_, row), tfidf_cos in zip(roles_df.iterrows(), tfidf_scores):
        req_skills = _split_skills(row["required_skills"])
        pref_skills = _split_skills(row["preferred_skills"])

        matched_req = [s for s in req_skills if s.lower() in extracted_set_lower]
        missing_req = [s for s in req_skills if s.lower() not in extracted_set_lower]
        matched_pref = [s for s in pref_skills if s.lower() in extracted_set_lower]
        missing_pref = [s for s in pref_skills if s.lower() not in extracted_set_lower]

        req_ratio = (len(matched_req) / len(req_skills)) if req_skills else 0.0
        pref_ratio = (len(matched_pref) / len(pref_skills)) if pref_skills else 0.0

        blended = (
            WEIGHT_REQUIRED_SKILLS * req_ratio
            + WEIGHT_PREFERRED_SKILLS * pref_ratio
            + WEIGHT_TFIDF_COSINE * _normalize_tfidf(tfidf_cos)
        )
        match_score = round(min(100.0, max(0.0, blended * 100.0)), 1)

        results.append(
            RoleMatchResult(
                job_role=str(row["job_role"]).strip(),
                description=str(row["description"]).strip(),
                experience_level=str(row["experience_level"]).strip(),
                match_score=match_score,
                tfidf_cosine=round(tfidf_cos, 4),
                required_skill_coverage=round(req_ratio * 100.0, 1),
                preferred_skill_coverage=round(pref_ratio * 100.0, 1),
                required_skills=req_skills,
                preferred_skills=pref_skills,
                matched_required=matched_req,
                missing_required=missing_req,
                matched_preferred=matched_pref,
                missing_preferred=missing_pref,
            )
        )

    results.sort(key=lambda r: (r.match_score, r.tfidf_cosine, r.required_skill_coverage), reverse=True)
    return results


def recommend_top_roles(results: Sequence[RoleMatchResult], top_n: int = 3) -> List[RoleMatchResult]:
    """Return the top N highest-scoring recommended roles."""
    return list(results[:top_n])


def match_custom_job_description(
    resume_text: str,
    extracted_skills: Sequence[str],
    custom_jd_text: str,
    jd_title: str = "Custom Job Description",
    skill_dict_df: Optional[pd.DataFrame] = None,
) -> RoleMatchResult:
    """Compare a resume against a user-supplied custom job description."""
    jd_clean = clean_text(custom_jd_text, remove_personal_info=True)
    jd_skills_result = extract_skills(jd_clean, dictionary_df=skill_dict_df, already_cleaned=True)
    required_skills = jd_skills_result.skills_found

    resume_clean = clean_text(resume_text, remove_personal_info=True)
    resume_match_doc = f"{resume_clean} {' '.join(clean_text(s) for s in extracted_skills)}".strip()
    tfidf_cos = _compute_tfidf_scores(resume_match_doc, [jd_clean])[0]

    extracted_set_lower = {s.lower() for s in extracted_skills}
    matched_req = [s for s in required_skills if s.lower() in extracted_set_lower]
    missing_req = [s for s in required_skills if s.lower() not in extracted_set_lower]

    req_ratio = (len(matched_req) / len(required_skills)) if required_skills else _normalize_tfidf(tfidf_cos)

    if required_skills:
        blended = (0.70 * req_ratio) + (0.30 * _normalize_tfidf(tfidf_cos))
    else:
        blended = _normalize_tfidf(tfidf_cos)

    match_score = round(min(100.0, max(0.0, blended * 100.0)), 1)

    return RoleMatchResult(
        job_role=jd_title.strip() or "Custom Job Description",
        description=custom_jd_text.strip()[:300] + ("..." if len(custom_jd_text.strip()) > 300 else ""),
        experience_level="Custom JD",
        match_score=match_score,
        tfidf_cosine=round(tfidf_cos, 4),
        required_skill_coverage=round(req_ratio * 100.0, 1),
        preferred_skill_coverage=0.0,
        required_skills=required_skills,
        preferred_skills=[],
        matched_required=matched_req,
        missing_required=missing_req,
        matched_preferred=[],
        missing_preferred=[],
    )


def results_to_dataframe(results: Sequence[RoleMatchResult]) -> pd.DataFrame:
    """Convert a list of RoleMatchResult objects into a display-friendly DataFrame."""
    return pd.DataFrame(
        [
            {
                "Rank": idx + 1,
                "Job Role": r.job_role,
                "Match Score (%)": r.match_score,
                "TF-IDF Cosine": r.tfidf_cosine,
                "Required Skills (%)": r.required_skill_coverage,
                "Preferred Skills (%)": r.preferred_skill_coverage,
                "Matched Required": f"{len(r.matched_required)}/{len(r.required_skills)}",
                "Level": r.experience_level,
            }
            for idx, r in enumerate(results)
        ]
    )
