"""Read a resume and turn it into a skill inventory with evidence strength.

Not every mention of a skill is worth the same. A recruiter reading "Kubernetes"
in a skills list treats it very differently from "migrated 40 services to
Kubernetes" under a job title, and the whole point of scoring is to model how a
human reads the page. So each skill records the strongest section it appears in.

.docx is parsed from the underlying XML rather than with python-docx: one less
dependency, and the file format is a zip of XML that is stable enough to read
directly.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from enum import IntEnum
from pathlib import Path

from pydantic import BaseModel, Field

from . import skills as skills_mod

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class Evidence(IntEnum):
    """How strongly a resume backs a skill. Higher is more convincing."""

    NONE = 0
    LISTED = 1  # named in the skills section only
    COURSEWORK = 2  # a class you took
    PROJECT = 3  # you built something with it
    EMPLOYMENT = 4  # you were paid to do it

    @property
    def label(self) -> str:
        return self.name.lower()


# Section headings, mapped to the evidence weight their contents carry. Matched
# against short standalone lines, which is how every resume marks a section.
_SECTIONS: list[tuple[Evidence, re.Pattern[str]]] = [
    (
        Evidence.EMPLOYMENT,
        re.compile(
            r"^(work\s+)?experience$|^employment|^professional\s+experience|"
            r"^internships?$|^research\s+experience",
            re.I,
        ),
    ),
    (Evidence.PROJECT, re.compile(r"^(selected\s+|academic\s+)?projects?$|^publications?$", re.I)),
    (Evidence.COURSEWORK, re.compile(r"^education$|^coursework|^certifications?$", re.I)),
    (
        Evidence.LISTED,
        re.compile(r"^technical\s+skills$|^skills$|^technologies$|^tools", re.I),
    ),
]

_OTHER_SECTION = re.compile(
    r"^(leadership|extracurricular\w*|activities|awards|honors|interests|"
    r"volunteer\w*|summary|objective)\b",
    re.I,
)


def docx_text(path: Path) -> str:
    """Plain text of a .docx, one line per paragraph."""
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    lines = []
    for para in root.iter(f"{_W}p"):
        # A tab is whitespace, not nothing: a right-aligned date column would
        # otherwise weld itself to the preceding word ("Engineer2026").
        text = "".join(
            (" " if node.tag == f"{_W}tab" else (node.text or ""))
            for node in para.iter()
            if node.tag in (f"{_W}t", f"{_W}tab")
        )
        if text.strip():
            lines.append(text.strip())
    return "\n".join(lines)


def read_text(path: Path) -> str:
    """Resume text from .docx, .txt or .md.

    PDF is intentionally unsupported: text extraction from PDF needs another
    dependency and gets bullet ordering wrong often enough to distort scoring.
    Keep the .docx as the source of truth and export the PDF from it.
    """
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return docx_text(path)
    if suffix in {".txt", ".md"}:
        return path.read_text()
    raise ValueError(
        f"cannot read {path.name}: use .docx, .txt or .md "
        "(PDF text extraction is too lossy to score against)"
    )


def split_sections(text: str) -> dict[Evidence, str]:
    """Group the resume's lines by the evidence weight of their section."""
    buckets: dict[Evidence, list[str]] = {e: [] for e in Evidence if e}
    current = Evidence.LISTED
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Headings are short. A bullet that happens to start with "Projects"
        # must not be mistaken for one.
        if len(stripped) <= 40:
            matched = next((e for e, pat in _SECTIONS if pat.match(stripped)), None)
            if matched is not None:
                current = matched
                continue
            if _OTHER_SECTION.match(stripped):
                current = Evidence.LISTED
                continue
        buckets[current].append(stripped)
    return {evidence: "\n".join(lines) for evidence, lines in buckets.items() if lines}


class Resume(BaseModel):
    """One resume variant, reduced to what it can prove."""

    variant: str  # "ml", "swe", ...
    path: Path
    text: str = ""
    # canonical skill -> strongest section it appears in
    skills: dict[str, Evidence] = Field(default_factory=dict)

    @classmethod
    def load(cls, variant: str, path: Path) -> Resume:
        text = read_text(path)
        sections = split_sections(text)
        found: dict[str, Evidence] = {}
        for evidence, block in sections.items():
            for skill in skills_mod.extract(block):
                if found.get(skill, Evidence.NONE) < evidence:
                    found[skill] = evidence
        return cls(variant=variant, path=path, text=text, skills=found)

    def evidence_for(self, skill: str) -> Evidence:
        return self.skills.get(skill, Evidence.NONE)

    def has(self, skill: str) -> bool:
        return skill in self.skills

    @property
    def placeholders(self) -> list[str]:
        """Unfilled `[bracket]` metrics. These must not reach a recruiter."""
        return re.findall(r"\[[^\]\n]{1,40}\]", self.text)


def load_resumes(paths: dict[str, Path]) -> dict[str, Resume]:
    """Load every configured variant, skipping any file that is missing."""
    return {
        variant: Resume.load(variant, path) for variant, path in paths.items() if path.exists()
    }
