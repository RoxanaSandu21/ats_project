import fitz
import re
from typing import List, Tuple

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF while preserving page-level line breaks."""
    try:
        with fitz.open(pdf_path) as doc:
            return "\n".join(page.get_text("text") for page in doc)
    except Exception as exc:
        print(f"[NLP] PDF parsing error: {exc}")
        return ""


def _strip_bullet(line: str) -> Tuple[str, bool]:
    match = re.match(r"^\s*([•●▪◦*\-–—]+|\d+[.)])\s*", line)
    if match:
        return line[match.end():].strip(), True
    return line.strip(), False


def _looks_like_heading(line: str) -> bool:
    """Identify short title-like lines so they are not merged into body text."""
    words = line.split()
    if not words or len(words) > 8 or line.endswith((".", "?", "!", ":", ";", ",")):
        return False
    if re.search(r"\b(?:19|20)\d{2}\b", line):
        return True
    # Short title-case / uppercase lines are usually CV headings or role titles.
    letters = [char for char in line if char.isalpha()]
    if letters and (all(char.isupper() for char in letters) or
                    sum(word[:1].isupper() for word in words if word) >= max(2, len(words) - 2)):
        return True
    return False


def _join_wrapped_lines(text: str) -> List[str]:
    """
    Rejoin PDF visual line wraps without merging distinct bullets or headings.
    A wrapped continuation commonly starts in lowercase or closes punctuation
    opened on the previous physical line.
    """
    logical_lines = []
    current = ""

    for raw_line in text.replace("\u200b", "").splitlines():
        line, is_bullet = _strip_bullet(raw_line)
        if not line:
            if current:
                logical_lines.append(current.strip())
                current = ""
            continue

        if not current:
            current = line
            continue

        current_ends_sentence = current.rstrip().endswith((".", "?", "!", ";"))
        continuation = (
            line[:1].islower()
            or line.startswith((")", "]", ",", ";", ":"))
            or current.rstrip().endswith((",", "(", "/", "-", "–", "and", "or"))
        )
        if is_bullet or current_ends_sentence or _looks_like_heading(line):
            logical_lines.append(current.strip())
            current = line
        elif continuation:
            current = f"{current.rstrip()} {line.lstrip()}"
        else:
            logical_lines.append(current.strip())
            current = line

    if current:
        logical_lines.append(current.strip())
    return logical_lines


def split_into_sentences(text: str) -> List[str]:
    """Split text into contextual units while repairing common PDF line wraps."""
    chunks = []
    for logical_line in _join_wrapped_lines(text):
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", logical_line)
        for part in parts:
            # Semicolon-separated job duties often contain separate criteria.
            clauses = re.split(r"\s*;\s*(?=[A-Z])", part) if ";" in part else [part]
            chunks.extend(
                re.sub(r"\s+", " ", clause).strip()
                for clause in clauses
                if len(clause.strip()) >= 3
            )
    return chunks

