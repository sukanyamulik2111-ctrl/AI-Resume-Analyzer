"""Resume upload validation and in-memory text extraction for PDF and DOCX files.

Processes uploaded files strictly in memory without storing resumes permanently
on disk unless the user explicitly consents to saving a generated report.
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from docx import Document
from pypdf import PdfReader

from text_cleaner import detect_sections

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
DEFAULT_MAX_FILE_SIZE_MB = float(os.getenv("MAX_UPLOAD_SIZE_MB", "5"))


class ResumeValidationError(ValueError):
    """Raised when an uploaded resume fails type, size, or parsing checks."""


@dataclass
class ParsedResume:
    """Container for validated and extracted resume metadata and raw text."""

    filename: str
    file_type: str
    file_size_bytes: int
    page_count: int
    raw_text: str
    char_count: int
    word_count: int


@dataclass
class ResumeCheckResult:
    """Result of heuristic check verifying whether extracted text looks like a resume."""

    is_likely_resume: bool
    confidence: int
    detected_sections: List[str]
    non_resume_markers: List[str]
    reason: str


_NON_RESUME_PATTERNS: List[Tuple[str, str, int]] = [
    (r"\bproject\s+objective\b", "Project Objective", 22),
    (r"\bproblem\s+statement\b", "Problem Statement", 22),
    (r"\bexpected\s+student\s+outcome\b", "Expected Student Outcome", 25),
    (r"\bstudent\s+project\s+guidance\b", "Student Project Guidance", 28),
    (r"\bminimum\s+features\b", "Minimum Features", 22),
    (r"\bfinal\s+deliverables\b", "Final Deliverables", 22),
    (r"\bsuggested\s+viva\s+questions\b", "Suggested Viva Questions", 28),
    (r"\bsuggested\s+folder\s+structure\b", "Suggested Folder Structure", 25),
    (r"\bdevelopment\s+plan\b", "Development Plan", 18),
    (r"\bmodule\s+\d+\s*:", "Module Heading", 18),
    (r"\bquestion\s+paper\b", "Question Paper", 28),
    (r"\bsyllabus\b", "Syllabus", 22),
    (r"\brubric\b", "Grading Rubric", 22),
    (r"\btax\s+invoice\b", "Tax Invoice", 30),
    (r"\binvoice\s+(?:no|number|#)\b", "Invoice Number", 30),
    (r"\bbill\s+to\b", "Bill To", 24),
    (r"\bship\s+to\b", "Ship To", 24),
    (r"\bsubtotal\b", "Subtotal", 24),
    (r"\bamount\s+due\b", "Amount Due", 25),
    (r"\bpayment\s+terms\b", "Payment Terms", 22),
    (r"\breceipt\s+(?:no|number|#)\b", "Receipt Number", 26),
    (r"\border\s+confirmation\b", "Order Confirmation", 25),
    (r"\btable\s+of\s+contents\b", "Table of Contents", 20),
    (r"\bchapter\s+\d+\b", "Chapter Heading", 20),
    (r"\bliterature\s+review\b", "Literature Review", 20),
    (r"\bbibliography\b", "Bibliography", 18),
    (r"\bterms\s+and\s+conditions\b", "Terms and Conditions", 24),
    (r"\bprivacy\s+policy\b", "Privacy Policy", 22),
    (r"\ball\s+rights\s+reserved\b", "Copyright Notice", 18),
    (r"\blicense\s+agreement\b", "License Agreement", 24),
]

_EDUCATION_TERMS = re.compile(
    r"\b(?:b\.?\s*tech|b\.?\s*e\.?|b\.?\s*sc|b\.?\s*a\.?|m\.?\s*tech|m\.?\s*sc|"
    r"bca|mca|bba|mba|ph\.?\s*d|bachelor(?:'s)?|master(?:'s)?|undergraduate|"
    r"postgraduate|cgpa|gpa|coursework|university|college|institute\s+of|"
    r"graduated|expected\s+graduation|higher\s+secondary)\b",
    re.IGNORECASE,
)

_PROFILE_TERMS = re.compile(
    r"(?:[\w.+-]+@[\w-]+\.[\w.-]+|\blinkedin\b|\bgithub\b|\bportfolio\b|"
    r"\bcurriculum\s+vitae\b|\bresume\b|\bphone\b|\bmobile\b)",
    re.IGNORECASE,
)

_CAREER_VERBS = re.compile(
    r"\b(?:developed|implemented|designed|engineered|built|created|managed|led|"
    r"collaborated|maintained|analyzed|deployed|optimized|automated|intern(?:ship)?|"
    r"volunteer|worked\s+on|responsible\s+for|proficient\s+in|hands-on\s+experience)\b",
    re.IGNORECASE,
)


def validate_resume_content(raw_text: str, page_count: int = 1) -> ResumeCheckResult:
    """Heuristically verify whether an uploaded PDF/DOCX actually resembles a resume.

    Prevents random documents (project guides, invoices, textbooks, articles) from
    receiving misleading job-role match scores.
    """
    text = (raw_text or "").strip()
    words = text.split()
    if len(words) < 35:
        return ResumeCheckResult(
            is_likely_resume=False,
            confidence=0,
            detected_sections=[],
            non_resume_markers=["Too little readable text"],
            reason=(
                "This file contains fewer than 35 words, so it does not appear to be a complete resume."
            ),
        )

    sections = detect_sections(text)
    core_sections = [
        name
        for name in sections
        if name in {"Summary", "Skills", "Education", "Projects", "Experience", "Certifications", "Achievements"}
    ]

    score = 0
    # 1. Standalone resume section headings are the strongest positive indicator.
    score += min(len(core_sections) * 18, 60)

    # 2. Education / degree credentials.
    edu_hits = len(set(m.group(0).lower() for m in _EDUCATION_TERMS.finditer(text)))
    score += min(edu_hits * 7, 21)

    # 3. Contact / profile signals.
    profile_hits = len(set(m.group(0).lower() for m in _PROFILE_TERMS.finditer(text)))
    score += min(profile_hits * 6, 15)

    # 4. Career / project action verbs.
    verb_hits = len(set(m.group(0).lower() for m in _CAREER_VERBS.finditer(text)))
    score += min(verb_hits * 4, 16)

    # 5. Penalties for strong non-resume document patterns.
    text_lower = text.lower()
    non_resume_markers: List[str] = []
    penalty = 0
    for pattern, label, weight in _NON_RESUME_PATTERNS:
        if re.search(pattern, text_lower):
            non_resume_markers.append(label)
            penalty += weight

    if page_count >= 5 and len(core_sections) < 2:
        non_resume_markers.append(f"Long document ({page_count} pages, few resume sections)")
        penalty += 35

    final_score = max(0, min(100, score - min(penalty, 90)))

    strong_resume_structure = len(core_sections) >= 2 or (
        len(core_sections) >= 1 and edu_hits >= 1 and (profile_hits >= 1 or verb_hits >= 2)
    )
    too_many_non_resume_clues = penalty >= 35

    is_resume = (final_score >= 45) and strong_resume_structure and (not too_many_non_resume_clues)

    if is_resume:
        reason = (
            f"Looks like a valid resume (detected sections: {', '.join(core_sections) or 'general profile'})."
        )
    else:
        details = []
        if not core_sections:
            details.append("no standard resume headings (Skills, Education, Projects, Experience) were detected")
        elif len(core_sections) == 1:
            details.append(f"only one resume heading ({core_sections[0]}) was found")
        if non_resume_markers:
            preview = ", ".join(non_resume_markers[:5])
            details.append(f"contains non-resume document markers ({preview})")
        if not details:
            details.append("lacks typical resume structure, academic credentials, and career history signals")
        reason = "This file does not appear to be a resume because " + "; ".join(details) + "."

    return ResumeCheckResult(
        is_likely_resume=is_resume,
        confidence=final_score,
        detected_sections=core_sections,
        non_resume_markers=non_resume_markers,
        reason=reason,
    )


def get_file_extension(filename: str) -> str:
    """Return the normalized lowercase file extension."""
    return Path(filename).suffix.lower().strip()


def validate_uploaded_file(
    filename: str,
    file_size_bytes: int,
    max_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> Tuple[bool, str]:
    """Validate uploaded resume file extension and file size.

    Returns:
        Tuple of (is_valid, error_message). Error message is empty when valid.
    """
    if not filename or not filename.strip():
        return False, "Missing file name. Please upload a valid PDF or DOCX resume."

    ext = get_file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(e.upper().lstrip(".") for e in SUPPORTED_EXTENSIONS))
        return False, f"Unsupported file type '{ext or 'unknown'}'. Please upload {supported} only."

    if file_size_bytes <= 0:
        return False, "The uploaded file is empty. Please upload a resume with readable text."

    max_bytes = int(max_size_mb * 1024 * 1024)
    if file_size_bytes > max_bytes:
        size_mb = file_size_bytes / (1024 * 1024)
        return (
            False,
            f"File size ({size_mb:.2f} MB) exceeds the {max_size_mb:.0f} MB limit. "
            "Please upload a smaller file.",
        )

    return True, ""


def extract_text_from_pdf(file_bytes: bytes) -> Tuple[str, int]:
    """Extract text from every page of a PDF file held in memory."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ResumeValidationError(f"Could not read PDF file: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise ResumeValidationError(
                    "This PDF is password-protected. Please upload an unlocked PDF resume."
                )
        except ResumeValidationError:
            raise
        except Exception as exc:
            raise ResumeValidationError(
                "This PDF is encrypted and could not be unlocked for reading."
            ) from exc

    pages_text = []
    for page in reader.pages:
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            pages_text.append(text.strip())

    combined = "\n\n".join(pages_text).strip()
    return combined, len(reader.pages)


def extract_text_from_docx(file_bytes: bytes) -> Tuple[str, int]:
    """Extract text from every paragraph and table cell of a DOCX file in memory."""
    try:
        document = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ResumeValidationError(f"Could not read DOCX file: {exc}") from exc

    blocks = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    # Many student resumes place skills or education details inside tables.
    for table in document.tables:
        for row in table.rows:
            row_values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            unique_non_empty = []
            for val in row_values:
                if val and val not in unique_non_empty:
                    unique_non_empty.append(val)
            if unique_non_empty:
                blocks.append(" | ".join(unique_non_empty))

    combined = "\n".join(blocks).strip()
    # python-docx does not expose exact rendered page count without Word/LibreOffice.
    estimated_pages = max(1, (len(combined.split()) + 399) // 400) if combined else 0
    return combined, estimated_pages


def parse_resume(
    filename: str,
    file_bytes: bytes,
    max_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> ParsedResume:
    """Validate and extract text from an uploaded PDF or DOCX resume."""
    is_valid, error_msg = validate_uploaded_file(filename, len(file_bytes), max_size_mb)
    if not is_valid:
        raise ResumeValidationError(error_msg)

    ext = get_file_extension(filename)
    if ext == ".pdf":
        raw_text, page_count = extract_text_from_pdf(file_bytes)
        file_type = "PDF"
    elif ext == ".docx":
        raw_text, page_count = extract_text_from_docx(file_bytes)
        file_type = "DOCX"
    else:
        raise ResumeValidationError(f"Unsupported file extension: {ext}")

    if not raw_text.strip():
        raise ResumeValidationError(
            "No readable text was found in this file. If it is a scanned image PDF, "
            "please export a text-based PDF or DOCX resume."
        )

    words = raw_text.split()
    return ParsedResume(
        filename=Path(filename).name,
        file_type=file_type,
        file_size_bytes=len(file_bytes),
        page_count=page_count,
        raw_text=raw_text,
        char_count=len(raw_text),
        word_count=len(words),
    )


def parse_resume_path(file_path: str | Path) -> ParsedResume:
    """Read and parse a local resume file path (used for sample demos and tests)."""
    path = Path(file_path)
    if not path.exists():
        raise ResumeValidationError(f"Resume file not found: {path}")
    return parse_resume(path.name, path.read_bytes())


def extract_document_text(filename: str, file_bytes: bytes) -> str:
    """Extract text from an uploaded PDF, DOCX, or TXT job description."""
    ext = get_file_extension(filename)
    if ext == ".txt":
        try:
            return file_bytes.decode("utf-8", errors="replace").strip()
        except Exception as exc:
            raise ResumeValidationError(f"Could not read TXT file: {exc}") from exc
    return parse_resume(filename, file_bytes).raw_text
