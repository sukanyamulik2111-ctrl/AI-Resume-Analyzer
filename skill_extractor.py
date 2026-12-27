"""Controlled dictionary-based technical skill extraction and categorization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from text_cleaner import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SKILL_DICT_PATH = PROJECT_ROOT / "data" / "skill_dictionary.csv"


@dataclass
class SkillExtractionResult:
    """Structured result of skill extraction for a single resume or job description."""

    skills_found: List[str]
    skills_by_category: Dict[str, List[str]]
    skill_counts: Dict[str, int]
    weak_signal_skills: List[str]
    total_dictionary_skills: int
    details_df: pd.DataFrame


def load_skill_dictionary(path: str | Path = DEFAULT_SKILL_DICT_PATH) -> pd.DataFrame:
    """Load the controlled skill dictionary CSV."""
    df = pd.read_csv(path)
    required_cols = {"skill", "category", "aliases", "learning_topic", "est_weeks", "difficulty"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Skill dictionary missing required columns: {sorted(missing)}")
    df["skill"] = df["skill"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["aliases"] = df["aliases"].fillna("").astype(str)
    if "resource_hint" not in df.columns:
        df["resource_hint"] = ""
    else:
        df["resource_hint"] = df["resource_hint"].fillna("").astype(str)
    return df


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex pattern that preserves symbols like C++, C#, and .NET."""
    cleaned_alias = alias.strip().lower()
    escaped = re.escape(cleaned_alias)
    # Match when not immediately bordered by an ASCII letter or digit.
    # This handles symbols such as '+', '#', '.' cleanly without false substrings.
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


def _extract_mentions_count(cleaned_text: str, aliases: List[str]) -> int:
    """Count distinct non-overlapping matches of any alias for a skill."""
    total_hits = 0
    matched_spans: List[tuple[int, int]] = []

    # Sort longer aliases first so e.g. 'asp.net core' takes priority over '.net'.
    for alias in sorted({a.strip().lower() for a in aliases if a.strip()}, key=len, reverse=True):
        pattern = _compile_alias_pattern(alias)
        for match in pattern.finditer(cleaned_text):
            span = match.span()
            overlaps = any(not (span[1] <= s[0] or span[0] >= s[1]) for s in matched_spans)
            if not overlaps:
                matched_spans.append(span)
                total_hits += 1
    return total_hits


def extract_skills(
    text: str,
    dictionary_df: Optional[pd.DataFrame] = None,
    already_cleaned: bool = False,
) -> SkillExtractionResult:
    """Search resume text for controlled skills and group them by category."""
    if dictionary_df is None:
        dictionary_df = load_skill_dictionary()

    normalized_text = text if already_cleaned else clean_text(text, remove_personal_info=True)

    rows = []
    skills_found: List[str] = []
    skills_by_category: Dict[str, List[str]] = {}
    skill_counts: Dict[str, int] = {}
    weak_signal_skills: List[str] = []

    for _, row in dictionary_df.iterrows():
        skill_name = str(row["skill"]).strip()
        category = str(row["category"]).strip()
        alias_raw = str(row["aliases"])
        aliases = [a.strip() for a in alias_raw.split(";") if a.strip()]
        # Avoid auto-adding single-letter skill names (like "R") to prevent false positives.
        if (len(skill_name) >= 2 or not aliases) and skill_name.lower() not in {
            a.lower() for a in aliases
        }:
            aliases.append(skill_name)

        hits = _extract_mentions_count(normalized_text, aliases)
        if hits > 0:
            skills_found.append(skill_name)
            skill_counts[skill_name] = hits
            skills_by_category.setdefault(category, []).append(skill_name)
            if hits == 1:
                weak_signal_skills.append(skill_name)
            rows.append(
                {
                    "Skill": skill_name,
                    "Category": category,
                    "Mentions": hits,
                    "Signal Strength": "Strong (2+ mentions)" if hits >= 2 else "Mentioned once",
                }
            )

    details_df = (
        pd.DataFrame(rows).sort_values(["Category", "Mentions", "Skill"], ascending=[True, False, True]).reset_index(drop=True)
        if rows
        else pd.DataFrame(columns=["Skill", "Category", "Mentions", "Signal Strength"])
    )

    return SkillExtractionResult(
        skills_found=skills_found,
        skills_by_category=skills_by_category,
        skill_counts=skill_counts,
        weak_signal_skills=weak_signal_skills,
        total_dictionary_skills=len(dictionary_df),
        details_df=details_df,
    )


def get_skill_metadata_map(dictionary_df: Optional[pd.DataFrame] = None) -> Dict[str, Dict[str, str]]:
    """Build a quick lookup dictionary mapping canonical skill names to metadata."""
    if dictionary_df is None:
        dictionary_df = load_skill_dictionary()

    meta: Dict[str, Dict[str, str]] = {}
    for _, row in dictionary_df.iterrows():
        meta[str(row["skill"]).strip()] = {
            "category": str(row["category"]).strip(),
            "learning_topic": str(row["learning_topic"]).strip(),
            "est_weeks": int(row["est_weeks"]) if pd.notna(row["est_weeks"]) else 1,
            "difficulty": str(row["difficulty"]).strip(),
            "resource_hint": str(row.get("resource_hint", "")).strip(),
        }
    return meta
