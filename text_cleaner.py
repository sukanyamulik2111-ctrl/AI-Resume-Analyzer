"""Resume text cleaning, normalization, fairness filtering, and section detection.

Preserves important technical symbols such as C++, C#, .NET, Node.js, CI/CD, and
scikit-learn while removing boilerplate punctuation and repeated whitespace.
"""

from __future__ import annotations

import re
from typing import Dict, List

# Protected/personal attribute line patterns removed before matching to uphold
# Responsible AI fairness guidelines (Section 12 of the project guide).
_PROTECTED_LINE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(
        r"^\s*(?:gender|sex|age|dob|date\s+of\s+birth|born|religion|caste|community|"
        r"nationality|citizenship|marital\s+status|married|disability|handicapped|"
        r"race|ethnicity|languages?\s+spoken\s*:\s*|photo|photograph|passport|"
        r"father(?:'s)?\s+name|mother(?:'s)?\s+name|pronouns?|"
        r"e-?mail|phone|mobile|telephone|tel|contact(?:\s+no\.?|\s+number)?|"
        r"address|permanent\s+address|current\s+address|home\s+address|pin\s*code)\b.*$",
        re.IGNORECASE | re.MULTILINE,
    ),
]

# Inline personal/protected phrases that should never influence scoring.
_PROTECTED_INLINE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),  # email addresses
    re.compile(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,6}\b"),  # phone numbers
    re.compile(r"\b(?:male|female|non-binary|he/him|she/her|they/them)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:single|married|divorced|widowed)\b(?=\s*(?:[,;|.]|$))",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:hindu|muslim|christian|sikh|buddhist|jain|atheist|agnostic)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:indian|american|british|canadian|australian|german|french|chinese|japanese)\s+"
        r"(?:citizen|national|male|female|student|candidate|developer|engineer)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,2}\s*(?:years?\s+old|yrs?\s+old)\b", re.IGNORECASE),
    re.compile(r"\baged\s+\d{1,2}\b", re.IGNORECASE),
]

# Section heading recognition (optional advanced feature from Section 13).
_SECTION_HEADERS: Dict[str, List[str]] = {
    "Summary": ["summary", "objective", "career objective", "professional summary", "about", "profile"],
    "Skills": ["skills", "technical skills", "core competencies", "technologies", "tools & technologies", "tech stack"],
    "Education": ["education", "academic background", "academics", "qualifications"],
    "Projects": ["projects", "academic projects", "personal projects", "key projects", "selected projects"],
    "Experience": [
        "experience",
        "work experience",
        "professional experience",
        "internship",
        "internships",
        "employment history",
    ],
    "Certifications": ["certifications", "certificates", "licenses", "courses", "training"],
    "Achievements": ["achievements", "awards", "honors", "publications", "extracurricular"],
}

_HEADER_LOOKUP: Dict[str, str] = {}
for _canonical, _aliases in _SECTION_HEADERS.items():
    for _alias in _aliases:
        _HEADER_LOOKUP[_alias] = _canonical

# Map unicode bullets/dashes/quotes to ASCII spaces or hyphens.
_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2022": " ",  # bullet
        "\u25cf": " ",  # black circle
        "\u25aa": " ",  # small square
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\uf0b7": " ",  # common PDF bullet glyph
        "\ufb01": "fi",
        "\ufb02": "fl",
    }
)


def strip_personal_attributes(raw_text: str) -> str:
    """Remove protected personal attributes and contact details before scoring.

    This supports Responsible AI fairness requirements by ensuring the matcher
    ignores gender, age, religion, nationality, marital status, disability, and
    contact identifiers.
    """
    if not raw_text:
        return ""

    text = raw_text.translate(_UNICODE_REPLACEMENTS)
    for pattern in _PROTECTED_LINE_PATTERNS:
        text = pattern.sub(" ", text)
    for pattern in _PROTECTED_INLINE_PATTERNS:
        text = pattern.sub(" ", text)
    return text


def clean_text(raw_text: str, remove_personal_info: bool = False) -> str:
    """Clean and normalize unstructured resume text for skill search and TF-IDF.

    Preserves technical tokens such as C++, C#, .NET, Node.js, CI/CD, A/B, and
    scikit-learn while removing noisy punctuation and collapsing extra spaces.
    """
    if not raw_text:
        return ""

    text = strip_personal_attributes(raw_text) if remove_personal_info else raw_text
    text = text.translate(_UNICODE_REPLACEMENTS).lower()

    # Remove URLs (keep domain-less words if they appear elsewhere).
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Temporarily shield critical technical symbols so punctuation stripping keeps them.
    protected_tokens = [
        ("asp.net core", " __asp_net_core__ "),
        ("asp.net", " __asp_net__ "),
        (".net", " __dotnet__ "),
        ("c++", " __cpp__ "),
        ("c#", " __csharp__ "),
        ("node.js", " __nodejs__ "),
        ("react.js", " __reactjs__ "),
        ("ci/cd", " __cicd__ "),
        ("a/b", " __ab__ "),
        ("html/css", " __htmlcss__ "),
        ("scikit-learn", " __scikitlearn__ "),
        ("t-sql", " __tsql__ "),
        ("f1-score", " f1 score "),
        ("roc-auc", " roc auc "),
        ("cross-validation", " cross validation "),
    ]
    for original, token in protected_tokens:
        text = re.sub(
            rf"(?<![a-z0-9]){re.escape(original)}(?![a-z0-9])",
            token,
            text,
        )

    # Remove remaining punctuation except alphanumeric, spaces, and hyphens inside words.
    text = re.sub(r"[^a-z0-9_\s-]", " ", text)
    # Remove standalone hyphens while preserving hyphenated terms.
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)

    # Restore shielded technical tokens.
    restore_tokens = [
        ("__asp_net_core__", "asp.net core"),
        ("__asp_net__", "asp.net"),
        ("__dotnet__", ".net"),
        ("__cpp__", "c++"),
        ("__csharp__", "c#"),
        ("__nodejs__", "node.js"),
        ("__reactjs__", "react.js"),
        ("__cicd__", "ci/cd"),
        ("__ab__", "a/b"),
        ("__htmlcss__", "html/css"),
        ("__scikitlearn__", "scikit-learn"),
        ("__tsql__", "t-sql"),
    ]
    for token, original in restore_tokens:
        text = text.replace(token, original)

    # Collapse repeated spaces and newlines into single spaces.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def detect_sections(raw_text: str) -> Dict[str, str]:
    """Identify common resume sections such as Education, Skills, Projects, and Experience."""
    if not raw_text:
        return {}

    lines = raw_text.translate(_UNICODE_REPLACEMENTS).splitlines()
    sections: Dict[str, List[str]] = {}
    current_section: str | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Normalize potential section header (strip trailing colons/dashes/decoration).
        candidate = re.sub(r"^[\s\-:=|*#]+|[\s\-:=|*#]+$", "", stripped).lower()
        candidate_compact = re.sub(r"\s+", " ", candidate)

        if len(candidate_compact) <= 40 and candidate_compact in _HEADER_LOOKUP:
            current_section = _HEADER_LOOKUP[candidate_compact]
            sections.setdefault(current_section, [])
            continue

        if current_section:
            sections[current_section].append(stripped)

    return {
        name: "\n".join(content).strip()
        for name, content in sections.items()
        if "\n".join(content).strip()
    }
