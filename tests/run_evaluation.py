"""Run evaluation across anonymized sample resumes and populate test_cases.csv."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from job_matcher import match_resume_to_roles, recommend_top_roles  # noqa: E402
from resume_parser import parse_resume_path  # noqa: E402
from skill_extractor import extract_skills  # noqa: E402

SAMPLE_DIR = PROJECT_ROOT / "sample_resumes"
OUTPUT_CSV = PROJECT_ROOT / "test_cases.csv"
EVAL_CASES = [
    ("Resume A (PDF)", "resume_a_data_analyst.pdf", "Data Analyst"),
    ("Resume A (DOCX)", "resume_a_data_analyst.docx", "Data Analyst"),
    ("Resume B (DOCX)", "resume_b_ml_engineer.docx", "Machine Learning Engineer"),
    ("Resume C (PDF)", "resume_c_nlp_engineer.pdf", "NLP Engineer"),
    ("Resume D (DOCX)", "resume_d_cv_and_systems.docx", "Computer Vision Engineer"),
]


def main() -> None:
    rows = []
    passed = 0

    for label, filename, expected_role in EVAL_CASES:
        path = SAMPLE_DIR / filename
        parsed = parse_resume_path(path)
        skills = extract_skills(parsed.raw_text)
        matches = match_resume_to_roles(parsed.raw_text, skills.skills_found)
        top3 = recommend_top_roles(matches, top_n=3)
        top = top3[0]

        is_pass = top.job_role == expected_role
        if is_pass:
            passed += 1

        comments = (
            f"PASS - Detected {len(skills.skills_found)} skills; "
            f"Top-3: {', '.join(f'{r.job_role} ({r.match_score:.1f}%)' for r in top3)}"
            if is_pass
            else f"CHECK - Expected {expected_role} but ranked {top.job_role}"
        )

        rows.append(
            {
                "Test Resume": label,
                "File Name": filename,
                "Expected Top Role": expected_role,
                "Actual Top Role": top.job_role,
                "Match Score (%)": f"{top.match_score:.1f}",
                "TF-IDF Cosine": f"{top.tfidf_cosine:.4f}",
                "Required Skills (%)": f"{top.required_skill_coverage:.1f}",
                "Result": "PASS" if is_pass else "FAIL",
                "Comments": comments,
            }
        )

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Evaluation complete: {passed}/{len(EVAL_CASES)} matched expected top role.")
    print(f"Saved testing sheet to {OUTPUT_CSV}")
    for row in rows:
        print(
            f"  [{row['Result']}] {row['Test Resume']}: "
            f"expected={row['Expected Top Role']}, actual={row['Actual Top Role']} ({row['Match Score (%)']}%)"
        )


if __name__ == "__main__":
    main()
