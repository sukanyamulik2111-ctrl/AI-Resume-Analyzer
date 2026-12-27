"""Downloadable analysis report generator (PDF, Markdown/TXT, and JSON).

Reports are returned as in-memory bytes so they can be downloaded cleanly
without saving personal resume information on disk unless explicitly requested.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

from fpdf import FPDF

from job_matcher import RoleMatchResult
from roadmap_generator import SkillGapAnalysis

RESPONSIBLE_AI_DISCLAIMER = (
    "Responsible AI Notice: This analysis is for educational guidance only and is not an "
    "automated hiring or rejection decision. Match scores are heuristic/NLP estimates based "
    "only on job-related text (protected personal attributes such as gender, age, religion, "
    "nationality, marital status, disability, and photograph are excluded). Missing keywords "
    "do not always indicate missing ability."
)


def _pdf_safe(text: str) -> str:
    """Convert Unicode typography characters to latin-1 safe ASCII for built-in PDF fonts."""
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def build_text_report(
    filename: str,
    target_match: RoleMatchResult,
    top_roles: Sequence[RoleMatchResult],
    skills_by_category: Dict[str, List[str]],
    gap: SkillGapAnalysis,
) -> str:
    """Build a readable plain-text / Markdown analysis report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# AI Resume Analyzer & Job Recommendation Report",
        "",
        f"- **Resume File:** {filename}",
        f"- **Generated On:** {timestamp}",
        f"- **Target Role:** {target_match.job_role}",
        f"- **Resume Match Score:** {target_match.match_score:.1f}%",
        f"- **TF-IDF Cosine Similarity:** {target_match.tfidf_cosine:.4f}",
        f"- **Required Skill Coverage:** {target_match.required_skill_coverage:.1f}%",
        "",
        "## Recommended Top Roles",
    ]
    for idx, role in enumerate(top_roles, start=1):
        lines.append(
            f"{idx}. **{role.job_role}** - {role.match_score:.1f}% "
            f"(Required Skills: {role.required_skill_coverage:.0f}%, TF-IDF: {role.tfidf_cosine:.3f})"
        )

    lines.extend(["", "## Extracted Skills by Category"])
    if skills_by_category:
        for cat, skills in sorted(skills_by_category.items()):
            lines.append(f"- **{cat}:** {', '.join(skills)}")
    else:
        lines.append("- No dictionary skills detected.")

    lines.extend(["", f"## Skill-Gap Analysis for {target_match.job_role}"])
    lines.append(
        f"- **Skills Found ({len(gap.skills_found_for_role)}):** "
        + (", ".join(gap.skills_found_for_role) if gap.skills_found_for_role else "None")
    )
    lines.append(
        f"- **Missing Required Skills ({len(gap.missing_required_skills)}):** "
        + (", ".join(gap.missing_required_skills) if gap.missing_required_skills else "None")
    )
    lines.append(
        f"- **Missing Preferred Skills ({len(gap.missing_preferred_skills)}):** "
        + (", ".join(gap.missing_preferred_skills) if gap.missing_preferred_skills else "None")
    )
    if gap.weak_signal_skills:
        lines.append(
            f"- **Skills Mentioned Once (consider reinforcing in projects):** "
            + ", ".join(gap.weak_signal_skills)
        )

    lines.extend(["", "## Suggested Learning Roadmap"])
    if gap.roadmap:
        lines.append(f"Estimated duration: **{gap.estimated_total_weeks} week(s)**")
        lines.append("")
        for step in gap.roadmap:
            lines.append(
                f"- **{step.week_label} | {step.skill}** ({step.priority}, {step.difficulty})"
            )
            lines.append(f"  - Topic: {step.topic}")
            lines.append(f"  - Resource: {step.resource_hint}")
            lines.append(f"  - Practice: {step.practice_task}")
    else:
        lines.append("- Great coverage! No priority skill gaps found for this role.")

    lines.extend(["", "## Resume Improvement Suggestions"])
    for tip in gap.suggestions:
        lines.append(f"- {tip}")

    lines.extend(["", "---", f"> {RESPONSIBLE_AI_DISCLAIMER}", ""])
    return "\n".join(lines)


def build_json_report(
    filename: str,
    target_match: RoleMatchResult,
    all_matches: Sequence[RoleMatchResult],
    skills_by_category: Dict[str, List[str]],
    gap: SkillGapAnalysis,
) -> str:
    """Build a structured JSON representation of the analysis."""
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "resume_file": filename,
        "target_role": target_match.job_role,
        "match_score_percent": target_match.match_score,
        "tfidf_cosine_similarity": target_match.tfidf_cosine,
        "required_skill_coverage_percent": target_match.required_skill_coverage,
        "preferred_skill_coverage_percent": target_match.preferred_skill_coverage,
        "skills_by_category": skills_by_category,
        "skill_gap": {
            "found_for_role": gap.skills_found_for_role,
            "missing_required": gap.missing_required_skills,
            "missing_preferred": gap.missing_preferred_skills,
            "weak_signal_skills": gap.weak_signal_skills,
        },
        "learning_roadmap": [
            {
                "week": step.week_label,
                "skill": step.skill,
                "priority": step.priority,
                "category": step.category,
                "difficulty": step.difficulty,
                "topic": step.topic,
                "resource_hint": step.resource_hint,
                "practice_task": step.practice_task,
            }
            for step in gap.roadmap
        ],
        "suggestions": gap.suggestions,
        "all_role_rankings": [
            {
                "job_role": r.job_role,
                "match_score_percent": r.match_score,
                "tfidf_cosine_similarity": r.tfidf_cosine,
                "required_skill_coverage_percent": r.required_skill_coverage,
            }
            for r in all_matches
        ],
        "disclaimer": RESPONSIBLE_AI_DISCLAIMER,
    }
    return json.dumps(payload, indent=2)


def build_pdf_report(
    filename: str,
    target_match: RoleMatchResult,
    top_roles: Sequence[RoleMatchResult],
    skills_by_category: Dict[str, List[str]],
    gap: SkillGapAnalysis,
) -> bytes:
    """Build a polished downloadable PDF analysis report in memory using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(13, 71, 161)
    pdf.rect(0, 0, 210, 28, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(14, 7)
    pdf.cell(0, 8, _pdf_safe("AI Resume Analyzer & Job Recommendation Report"))
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(14, 16)
    pdf.cell(
        0,
        6,
        _pdf_safe(
            f"Resume: {filename}   |   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        ),
    )

    pdf.ln(22)
    pdf.set_text_color(30, 41, 59)

    def section_heading(title: str) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(13, 71, 161)
        pdf.cell(0, 7, _pdf_safe(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(191, 219, 254)
        pdf.line(pdf.get_x(), pdf.get_y(), 196, pdf.get_y())
        pdf.ln(2)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 10)

    # Summary Box
    pdf.set_fill_color(239, 246, 255)
    pdf.set_draw_color(147, 197, 253)
    y_start = pdf.get_y()
    pdf.rect(14, y_start, 182, 22, style="DF")
    pdf.set_xy(18, y_start + 3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(110, 7, _pdf_safe(f"Target Role: {target_match.job_role}"))
    pdf.set_text_color(13, 71, 161)
    pdf.cell(0, 7, _pdf_safe(f"Match Score: {target_match.match_score:.1f}%"), align="R")
    pdf.set_text_color(51, 65, 85)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_xy(18, y_start + 12)
    pdf.cell(
        0,
        6,
        _pdf_safe(
            f"Required Skills Coverage: {target_match.required_skill_coverage:.1f}%   |   "
            f"Preferred Skills Coverage: {target_match.preferred_skill_coverage:.1f}%   |   "
            f"TF-IDF Cosine: {target_match.tfidf_cosine:.4f}"
        ),
    )
    pdf.set_y(y_start + 26)

    # Recommended Roles
    section_heading("Top Recommended Job Roles")
    for idx, role in enumerate(top_roles, start=1):
        pdf.cell(
            0,
            6,
            _pdf_safe(
                f"{idx}. {role.job_role}  -  {role.match_score:.1f}%  "
                f"(Required: {role.required_skill_coverage:.0f}%, TF-IDF: {role.tfidf_cosine:.3f})"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # Extracted Skills
    section_heading("Extracted Skills by Category")
    if skills_by_category:
        for cat, skills in sorted(skills_by_category.items()):
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.write(5.5, _pdf_safe(f"{cat}: "))
            pdf.set_font("Helvetica", "", 9.5)
            pdf.multi_cell(0, 5.5, _pdf_safe(", ".join(skills)), new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.cell(0, 6, "No dictionary skills detected.", new_x="LMARGIN", new_y="NEXT")

    # Skill Gap
    section_heading(f"Skill-Gap Analysis - {target_match.job_role}")
    found_str = ", ".join(gap.skills_found_for_role) if gap.skills_found_for_role else "None"
    miss_req_str = ", ".join(gap.missing_required_skills) if gap.missing_required_skills else "None"
    miss_pref_str = ", ".join(gap.missing_preferred_skills) if gap.missing_preferred_skills else "None"

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.write(5.5, "Matched Skills: ")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5.5, _pdf_safe(found_str), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.write(5.5, "Missing Required Skills: ")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5.5, _pdf_safe(miss_req_str), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.write(5.5, "Missing Preferred Skills: ")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5.5, _pdf_safe(miss_pref_str), new_x="LMARGIN", new_y="NEXT")

    # Learning Roadmap
    section_heading(f"Personalized Learning Roadmap ({gap.estimated_total_weeks} week estimate)")
    if gap.roadmap:
        for step in gap.roadmap:
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.cell(
                0,
                5.5,
                _pdf_safe(f"{step.week_label} - {step.skill} ({step.priority}, {step.difficulty})"),
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.set_font("Helvetica", "", 9)
            pdf.multi_cell(0, 5, _pdf_safe(f"Topic: {step.topic}"), new_x="LMARGIN", new_y="NEXT")
            pdf.multi_cell(0, 5, _pdf_safe(f"Resource: {step.resource_hint}"), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
    else:
        pdf.cell(
            0,
            6,
            "All listed required skills were found for this role.",
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # Resume Improvement Suggestions
    section_heading("Resume Improvement Suggestions")
    for tip in gap.suggestions:
        pdf.multi_cell(0, 5.2, _pdf_safe(f"- {tip}"), new_x="LMARGIN", new_y="NEXT")

    # Responsible AI Disclaimer Footer
    pdf.ln(4)
    pdf.set_fill_color(248, 250, 252)
    pdf.set_text_color(71, 85, 105)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.multi_cell(0, 4.8, _pdf_safe(RESPONSIBLE_AI_DISCLAIMER), fill=True)

    return bytes(pdf.output())


def save_report_locally(content: bytes | str, output_path: Path) -> Path:
    """Persist a report locally only when the user explicitly opts in."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        output_path.write_bytes(content)
    else:
        output_path.write_text(content, encoding="utf-8")
    return output_path
