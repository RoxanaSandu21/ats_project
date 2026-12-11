import fitz
import re
import unicodedata
from typing import List, Tuple

_INLINE_HEADING_PATTERN = re.compile(
    r"(?<![A-Za-z])("
    r"ideal candidate profiles?(?:,\s*talents?)?(?:,\s*and\s*desired qualifications?)?"
    r"|desired qualifications?|preferred qualifications?|nice[- ]to[- ]have"
    r"|minimum qualifications?|required qualifications?|your profile|role and responsibilities"
    r"|(?-i:Experience|Education)"
    r")\s*:",
    re.IGNORECASE,
)


_INLINE_HEADING_NO_COLON = re.compile(
    r"(?<![A-Za-z])((?-i:About [A-Z]\w+|What We Offer|Benefits|Support You(?:'|’)ll Have|"
    r"Role Overview|Key Responsibilities|Responsibilities|Skills (?:&|and) Experience|"
    r"Nice to Have|Required Qualifications|Diversity (?:&|and) Inclusion|Oferta noastră|"
    r"Your tasks))(?=\s+[A-Z])"
)
_INLINE_PHRASE_HEADING = re.compile(
    r"(you can be a perfect match to our team if you have|these should spark your interest|what we offer|we offer)\s*:",
    re.IGNORECASE,
)


def _isolate_job_headings(job_description: str) -> str:
    text = _INLINE_HEADING_PATTERN.sub(lambda m: f"\n\n{m.group(1)}:\n\n", job_description)
    text = _INLINE_PHRASE_HEADING.sub(lambda m: f"\n\n{m.group(1)}:\n\n", text)
    return _INLINE_HEADING_NO_COLON.sub(lambda m: f"\n\n{m.group(1)}\n\n", text)


def _section_for_heading(heading: str):
    """Map a job-ad heading to 'desired' / 'required'; None = leave the section unchanged."""
    lowered = heading.casefold().strip(" :-–—")
    if re.match(r"(ideal candidate|desired|preferred|nice[- ]to[- ]have|bonus)", lowered):
        return "desired"
    # Company description, benefits and role narrative: not candidate requirements.
    if re.match(
        r"(about\b|what we offer|we offer|benefits|perks|compensation|support you|"
        r"role overview|diversity|oferta|why\b)", lowered
    ):
        return "employer"
    if re.match(
        r"(minimum|required|requirements?|qualifications?|responsibilities|key responsibilities|"
        r"core functions|skills|your tasks|you can be a perfect match|these should spark|"
        r"your profile|role and responsibilities)", lowered
    ):
        return "required"
    return None


_INVISIBLE_SEPARATORS = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
# Variation selectors and the Unicode "tag" block carry no visible text. They are used to
# hide data inside text (watermarks, hidden prompts) and broke matching in several job ads.
_HIDDEN_CODEPOINTS = re.compile("[\ufe00-\ufe0f\U000e0100-\U000e01ef\U000e0000-\U000e007f]")


def sanitize_text(text: str) -> str:
    """Remove hidden characters; zero-width separators become spaces, never glue words."""
    text = unicodedata.normalize("NFC", text or "")
    text = _INVISIBLE_SEPARATORS.sub(" ", text)
    return _HIDDEN_CODEPOINTS.sub("", text)


def _fold_diacritics(text: str) -> str:
    """Iași == Iasi, whatever the keyboard or the comma/cedilla variant of ș/ț."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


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

