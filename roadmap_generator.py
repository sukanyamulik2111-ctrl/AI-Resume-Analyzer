"""Skill-gap analysis, rule-based learning roadmap, and resume improvement tips."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd

from job_matcher import RoleMatchResult
from skill_extractor import get_skill_metadata_map


@dataclass
class RoadmapStep:
    """A single week-indexed learning item in a generated study roadmap."""

    week_label: str
    skill: str
    priority: str
    category: str
    difficulty: str
    topic: str
    resource_hint: str
    practice_task: str


@dataclass
class SkillGapAnalysis:
    """Complete skill-gap report and guidance for a selected target role."""

    target_role: str
    match_score: float
    skills_found_for_role: List[str]
    missing_required_skills: List[str]
    missing_preferred_skills: List[str]
    weak_signal_skills: List[str]
    roadmap: List[RoadmapStep]
    suggestions: List[str]
    estimated_total_weeks: int


def _build_practice_task(skill: str, target_role: str) -> str:
    """Generate a concrete mini-project task to demonstrate a missing skill."""
    return (
        f"Build a small portfolio artifact using {skill} relevant to a {target_role} workflow "
        f"and document the problem, approach, and outcome in your resume."
    )


def generate_skill_gap_and_roadmap(
    role_match: RoleMatchResult,
    resume_weak_skills: Sequence[str],
    detected_sections: Dict[str, str],
    raw_resume_word_count: int,
    dictionary_df: Optional[pd.DataFrame] = None,
    max_preferred_items: int = 3,
) -> SkillGapAnalysis:
    """Generate skill-gap comparison, a week-by-week learning roadmap, and suggestions."""
    meta_map = get_skill_metadata_map(dictionary_df)

    # Skills relevant to the role that are already present in the resume.
    skills_found_for_role = list(role_match.matched_required) + list(role_match.matched_preferred)

    # Prioritize missing required skills first, then top missing preferred skills.
    missing_req = list(role_match.missing_required)
    missing_pref = list(role_match.missing_preferred)

    role_skills_lower = {s.lower() for s in (role_match.matched_required + role_match.matched_preferred)}
    weak_for_role = [s for s in resume_weak_skills if s.lower() in role_skills_lower]

    roadmap_items: List[tuple[str, str]] = [
        (skill, "High (Required)") for skill in missing_req
    ] + [
        (skill, "Medium (Preferred)") for skill in missing_pref[:max_preferred_items]
    ]

    roadmap: List[RoadmapStep] = []
    current_week = 1

    for skill, priority in roadmap_items:
        meta = meta_map.get(
            skill,
            {
                "category": "General",
                "learning_topic": f"Core concepts and hands-on practice in {skill}",
                "est_weeks": 1,
                "difficulty": "Intermediate",
                "resource_hint": f"Official {skill} documentation and beginner tutorials",
            },
        )
        duration = max(1, int(meta["est_weeks"]))
        if duration == 1:
            week_label = f"Week {current_week}"
        else:
            week_label = f"Weeks {current_week}–{current_week + duration - 1}"
        current_week += duration

        roadmap.append(
            RoadmapStep(
                week_label=week_label,
                skill=skill,
                priority=priority,
                category=str(meta["category"]),
                difficulty=str(meta["difficulty"]),
                topic=str(meta["learning_topic"]),
                resource_hint=str(meta["resource_hint"]),
                practice_task=_build_practice_task(skill, role_match.job_role),
            )
        )

    total_weeks = max(0, current_week - 1)
    suggestions = _generate_resume_suggestions(
        role_match=role_match,
        weak_for_role=weak_for_role,
        detected_sections=detected_sections,
        word_count=raw_resume_word_count,
    )

    return SkillGapAnalysis(
        target_role=role_match.job_role,
        match_score=role_match.match_score,
        skills_found_for_role=skills_found_for_role,
        missing_required_skills=missing_req,
        missing_preferred_skills=missing_pref,
        weak_signal_skills=weak_for_role,
        roadmap=roadmap,
        suggestions=suggestions,
        estimated_total_weeks=total_weeks,
    )


def _generate_resume_suggestions(
    role_match: RoleMatchResult,
    weak_for_role: Sequence[str],
    detected_sections: Dict[str, str],
    word_count: int,
) -> List[str]:
    """Provide practical, ethical resume improvement recommendations."""
    tips: List[str] = []

    if role_match.missing_required:
        preview = ", ".join(role_match.missing_required[:4])
        tips.append(
            f"If you already have experience with {preview}, add them explicitly with clear context "
            "in your Skills and Projects sections. Missing keywords do not always mean missing ability."
        )
    else:
        tips.append(
            f"You cover all listed required keywords for {role_match.job_role}. "
            "Strengthen impact by adding measurable outcomes to your projects and internships."
        )

    if weak_for_role:
        preview = ", ".join(weak_for_role[:4])
        tips.append(
            f"Skills mentioned only once ({preview}) can look stronger when demonstrated inside "
            "a project bullet point, coursework entry, or internship description."
        )

    for expected_section in ("Skills", "Education", "Projects", "Experience"):
        if expected_section not in detected_sections:
            tips.append(
                f"Consider adding a clearly labeled '{expected_section}' heading so both readers "
                "and ATS parsers can locate key information quickly."
            )

    if word_count < 180:
        tips.append(
            "Your resume text is relatively brief. Expand project descriptions to cover the problem, "
            "tools used, and concrete results achieved."
        )
    elif word_count > 1000:
        tips.append(
            "Your resume is quite long for an entry-level role. Trim older or unrelated details "
            "to keep the most relevant skills and projects prominent."
        )

    tips.append(
        "Avoid including protected personal attributes (age, gender, religion, nationality, "
        "marital status, disability, or photograph) on resumes."
    )
    return tips
