# Project Report: AI Resume Analyzer and Job Recommendation System

## 1. Objective & Problem Statement

Students frequently struggle to know whether their resume clearly communicates the skills expected for target technical roles, while recruiters receive high volumes of unstructured PDF and DOCX resumes. This project builds an explainable, NLP-based educational tool that extracts resume text, identifies technical skills, compares resumes against structured job roles (or custom job descriptions), ranks the top suitable roles, surfaces missing skills, and generates a practical learning roadmap.

## 2. Methodology & Pipeline

1. **In-Memory Resume Parsing (`resume_parser.py`):** Validates `.pdf` / `.docx` extensions and file size limits, then extracts text page-by-page (`pypdf`) or paragraph/table-by-table (`python-docx`) without persisting uploads to disk.
2. **Cleaning & Fairness Filtering (`text_cleaner.py`):** Lowercases text, strips contact info and protected demographic lines (gender, age, religion, nationality, marital status, disability), collapses extra whitespace, and shields technical tokens such as `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, and `scikit-learn`.
3. **Section Detection (`text_cleaner.py`):** Segments unstructured text into `Summary`, `Skills`, `Education`, `Projects`, `Experience`, `Certifications`, and `Achievements`.
4. **Controlled Skill Extraction (`skill_extractor.py`):** Matches resume content against `data/skill_dictionary.csv` (67 curated skills with aliases, categories, difficulty, and learning hints) using boundary-aware regular expressions and mention counts.
5. **TF-IDF Matching & Ranking (`job_matcher.py`):** Computes TF-IDF vectors (unigrams + bigrams) with a technical-symbol-aware token pattern and evaluates cosine similarity against `data/job_roles.csv` (8 job roles) or user-supplied custom job descriptions. The blended match score combines:
   - 55% Required skill coverage
   - 15% Preferred skill coverage
   - 30% Normalized TF-IDF cosine similarity (raw cosine similarity is also exposed)
6. **Skill-Gap Analysis & Roadmap (`roadmap_generator.py`):** Compares matched vs missing skills, flags skills mentioned only once, creates a prioritized week-by-week study roadmap, and provides ethical resume suggestions.
7. **Dashboard & Reports (`app.py`, `report_generator.py`):** Interactive Streamlit dashboard with Plotly charts and in-memory PDF, Markdown/TXT, and JSON report downloads.

## 3. Responsible AI Practices

- Educational guidance only — never used for automated hiring or rejection.
- Protected attributes (gender, age, religion, nationality, photograph, marital status, disability) are stripped before matching and verified via automated fairness unit tests.
- Uploaded resumes stay in memory; local report saving requires explicit opt-in consent.
- Clear disclaimers note that match scores are estimates and missing keywords do not always mean missing ability.

## 4. Suggested Viva Questions & Model Answers

### Q1. How do you extract text from a resume?
Using `pypdf.PdfReader` to read every page of a PDF file and `python-docx`'s `Document` class to read every paragraph and table cell of a DOCX file. Both run in memory via `io.BytesIO`, after validating file type and size.

### Q2. What is TF-IDF?
**Term Frequency–Inverse Document Frequency** converts text into numerical vectors. It gives higher weight to words that appear frequently in a specific document (high TF) while down-weighting common words appearing across all documents (low IDF), helping highlight distinctive technical terms.

### Q3. What does cosine similarity measure?
It measures the cosine of the angle between two non-zero vectors (values from `0` to `1` for non-negative TF-IDF vectors). A value closer to `1` means the resume and job role share a similar distribution of weighted terms regardless of minor length differences.

### Q4. Why can keyword matching miss relevant skills?
Because candidates may describe the same ability using synonyms, abbreviations, typos, or contextual phrasing not listed in the controlled dictionary (for example, writing *"built REST microservices"* instead of *"REST APIs"*, or *"predictive modeling"* without naming *"scikit-learn"*).

### Q5. When should you use Sentence Transformers?
When semantic meaning matters more than exact wording — for example, recognizing that *"trained image classifiers with transfer learning"* relates closely to *"computer vision & CNNs"* even if exact keywords differ. They are heavier to run and less instantly interpretable than TF-IDF, making them a strong advanced upgrade.

### Q6. Why should protected attributes be excluded?
Attributes such as gender, age, religion, nationality, marital status, disability, and photographs are irrelevant to job capability and can introduce unfair bias or discrimination. Responsible AI systems must evaluate only job-related skills, education, projects, and relevant experience.

### Q7. How is the match score calculated?
For predefined roles, the transparent blended score is:
`Match Score (%) = 100 × (0.55 × Required Skill Coverage + 0.15 × Preferred Skill Coverage + 0.30 × min(TF-IDF Cosine / 0.45, 1.0))`
Both the blended percentage and raw TF-IDF cosine similarity are shown to the user.

### Q8. What are the limitations of this project?
1. Controlled dictionary matching can miss unlisted phrasing or emerging tools.
2. Image-only scanned PDFs lack selectable text and need OCR preprocessing.
3. Short resumes or unconventional formatting can reduce section detection accuracy.
4. TF-IDF captures lexical overlap rather than deep semantic context or project quality.
5. Scores are estimates meant for self-improvement, not hiring decisions.
