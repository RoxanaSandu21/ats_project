import re
from datetime import date
from typing import List

def _looks_like_cv_heading(text: str) -> bool:
    words = text.split()
    if len(words) <= 8 and not re.search(r"[.!?]", text):
        letters = [char for char in text if char.isalpha()]
        if letters and sum(word[:1].isupper() for word in words if word) >= max(2, len(words) - 1):
            return True
    return False


def _is_skills_list(text: str) -> bool:
    """Recognize common CV skill-section labels without classifying prose as a list."""
    lowered = re.sub(r"\s+", " ", text.casefold()).strip()
    if re.search(
        r"^(?:technical )?skills?\s*:?$|^(?:technical )?skills?\s*:",
        lowered,
    ):
        return True
    if re.search(
        r"^(?:technologies|technical skills|core competencies|programming languages)\s*:?$|"
        r"^(?:technologies|technical skills|core competencies|programming languages)\s*:",
        lowered,
    ):
        return True
    return any(label in lowered for label in (
        "tools used:", "languages:", "frameworks", "databases:", "tools:",
        "cloud & databases:", "devops & tools:", "frameworks & libraries:",
    ))


_ENGLISH_FUNCTION_WORDS = frozenset({
    "the", "and", "of", "to", "for", "with", "from", "that", "this", "which",
    "who", "where", "when", "while", "although", "because", "is", "are", "was",
    "were", "be", "been", "have", "has", "had", "will", "can", "do", "does",
    "did", "not", "into", "through", "during", "between", "within", "without",
    "a", "i", "in", "my", "our", "their", "they", "we", "you", "it", "its",
    "these", "those", "also", "as", "on", "at", "by", "or", "an", "all",
})
_ENGLISH_DISTINCTIVE_WORDS = frozenset({
    "developed", "implemented", "designed", "created", "managed", "supported",
    "customers", "users", "application", "project", "experience", "responsibilities",
    "education", "university", "skills", "team", "worked", "built", "provided",
})
_CV_DATE_PATTERN = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+\d{4}\b|\b(?:19|20)\d{2}\b|\b(?:present|current|now)\b",
    re.IGNORECASE,
)


def _chunk_cv_context(text: str, max_chars: int = 420) -> List[str]:
    """Create exact source lines and overlapping windows retaining CV context.

    Windows keep a role/title close to the organization and dates that follow it.
    This is important for customer-facing roles whose CVs list the title but do
    not include a separate responsibilities paragraph.
    """
    lines = []
    for raw_line in text.replace("\u200b", "").splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        while len(line) > max_chars:
            split_at = line.rfind(" ", 0, max_chars)
            if split_at <= 0:
                split_at = max_chars
            piece = line[:split_at].strip()
            if piece:
                lines.append(piece)
            line = line[split_at:].strip()
        if line:
            lines.append(line)

    chunks = list(lines)
    start = 0
    while start < len(lines):
        window = []
        end = start
        while end < len(lines):
            candidate = "\n".join(window + [lines[end]])
            if window and len(candidate) > max_chars:
                break
            window.append(lines[end])
            end += 1
        if len(window) > 1:
            chunks.append("\n".join(window))
        if end >= len(lines):
            break
        start = max(start + 1, end - 2)

    unique = []
    seen = set()
    for chunk in chunks:
        key = re.sub(r"\s+", " ", chunk.casefold()).strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def _looks_like_english_resume(text: str) -> bool:
    """Detect an English-language CV; this supports written English only."""
    words = re.findall(r"\b[a-z]+\b", text.casefold())
    if len(words) < 35:
        return False
    common = [word for word in words if word in _ENGLISH_FUNCTION_WORDS]
    distinctive = {word for word in words if word in _ENGLISH_DISTINCTIVE_WORDS}
    return (
        len(common) >= 6
        and len(common) / len(words) >= 0.04
        and len(distinctive) >= 2
    )


def _find_english_writing_sample(text: str) -> str:
    """Return one exact, readable CV excerpt demonstrating written English."""
    candidates = []
    for chunk in _chunk_cv_context(text):
        words = re.findall(r"\b[a-z]+\b", chunk.casefold())
        common = sum(word in _ENGLISH_FUNCTION_WORDS for word in words)
        distinctive = {word for word in words if word in _ENGLISH_DISTINCTIVE_WORDS}
        if len(words) >= 8 and common >= 2 and common / len(words) >= 0.04:
            candidates.append((common, len(words), len(distinctive), len(chunk), chunk))
    if candidates:
        return max(candidates, key=lambda item: (item[0], item[1], item[2], item[3]))[4]
    fallback = [
        (len(re.findall(r"\b[a-z]+\b", chunk.casefold())), len(chunk), chunk)
        for chunk in _chunk_cv_context(text)
    ]
    fallback = [item for item in fallback if item[0] >= 8]
    return max(fallback, key=lambda item: (item[0], item[1]))[2] if fallback else ""


def extract_cv_evidence(cv_text: str) -> List[dict]:
    """
    Build source-grounded evidence from sentences and overlapping CV context.
    In contrast to isolated sentence-only extraction, windows preserve role,
    employer, dates, project headings, and the text immediately following them.
    """
    raw_items = []
    for sentence in split_into_sentences(cv_text):
        if _looks_like_cv_heading(sentence):
            evidence_type = "heading_or_title"
        elif _is_skills_list(sentence):
            evidence_type = "skills_list"
        elif _has_action_cue(sentence):
            evidence_type = "action_statement"
        else:
            evidence_type = "context"
        raw_items.append((sentence, evidence_type))

    for chunk in _chunk_cv_context(cv_text):
        if len(chunk.strip()) < 18:
            continue
        lowered = chunk.casefold()
        # A project window containing both an action and its "Tools Used"
        # line is evidence of applying those tools, not merely a skills list.
        if _has_action_cue(chunk):
            evidence_type = "action_statement"
        elif _is_skills_list(chunk):
            evidence_type = "skills_list"
        elif _CV_DATE_PATTERN.search(chunk) and len(chunk.splitlines()) > 1:
            evidence_type = "experience_context"
        elif _looks_like_cv_heading(chunk):
            evidence_type = "heading_or_title"
        else:
            evidence_type = "context_window"
        raw_items.append((chunk, evidence_type))

    # A CV written in English is a source-grounded writing sample. It can support
    # written use of English, but never spoken proficiency by itself.
    if _looks_like_english_resume(cv_text):
        writing_sample = _find_english_writing_sample(cv_text)
        if writing_sample:
            raw_items.append((writing_sample, "language_context"))

    evidence = []
    by_normalized_text = {}
    for text, evidence_type in raw_items:
        normalized = re.sub(r"\s+", " ", text.casefold()).strip()
        if not normalized:
            continue

        # The chosen English writing sample often duplicates a sentence/context
        # window already added above. Merge its language marker instead of
        # dropping it during deduplication.
        existing = by_normalized_text.get(normalized)
        if existing is not None:
            if evidence_type == "language_context":
                existing["is_english_writing_sample"] = True
                existing["language_context_label"] = "English-language resume excerpt"
            continue

        entities = _unique_entities(text)
        item = {
            "text": text,
            "quote": text,
            "label": (
                "English-language resume excerpt" if evidence_type == "language_context"
                else "CV context excerpt"
            ),
            "type": evidence_type,
            "evidence_type": evidence_type,
            "entities": [{"text": entity["text"], "type": entity["type"]} for entity in entities],
            "is_english_writing_sample": evidence_type == "language_context",
        }
        if evidence_type == "language_context":
            item["language_context_label"] = "English-language resume excerpt"
        evidence.append(item)
        by_normalized_text[normalized] = item

    return evidence

_EDUCATION_MONTH_PATTERN = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_EDUCATION_DATE_TOKEN_PATTERN = (
    rf"(?:{_EDUCATION_MONTH_PATTERN}\.?\s+)?(?:19|20)\d{{2}}"
)
_EDUCATION_DATE_RANGE_PATTERN = re.compile(
    rf"\b(?P<start>{_EDUCATION_DATE_TOKEN_PATTERN})\s*(?:[-–—]|to)\s*"
    rf"(?P<end>{_EDUCATION_DATE_TOKEN_PATTERN}|present|current|ongoing)\b",
    re.IGNORECASE,
)
_EDUCATION_IN_PROGRESS_PATTERN = re.compile(
    r"\b(?:in progress|currently enrolled|currently pursuing|pursuing a degree|"
    r"studying toward|expected graduation|expected completion|degree in progress)\b",
    re.IGNORECASE,
)
_EDUCATION_COMPLETED_PATTERN = re.compile(
    r"\b(?:graduated|degree awarded|degree conferred|graduation completed|"
    r"earned (?:a )?(?:bachelor|baccalaureate)|completed (?:a )?(?:bachelor|baccalaureate))\b",
    re.IGNORECASE,
)

# Programme names for established engineering disciplines. These are academic
# field aliases, not candidate-skill keywords; they are used only when the job
# asks for an engineering or related degree and the CV shows a completed,
# university-linked programme lasting at least three academic years.
_RELATED_ENGINEERING_PROGRAM_PATTERN = re.compile(
    r"\b(?:microelectronics|optoelectronics|nanotechnolog(?:y|ies)|electronics|"
    r"telecommunications?|robotics|mechatronics|automation|electrical|electronic|"
    r"mechanical|computer engineering|information technology|informatics)\b",
    re.IGNORECASE,
)

_EXPERIENCE_SECTION_HEADING_PATTERN = re.compile(
    r"^(?:professional\s+experience|work\s+experience|employment\s+history|experience)\s*:?$",
    re.IGNORECASE,
)
_EXPERIENCE_SECTION_END_PATTERN = re.compile(
    r"^(?:education|academic\s+background|projects?|selected\s+projects|"
    r"skills?|technical\s+skills|technologies|certifications?|languages|"
    r"additional\s+information|interests?)\s*:?$",
    re.IGNORECASE,
)
_SOFTWARE_ROLE_PATTERN = re.compile(
    r"\b(?:software|java|python|backend|back[- ]end|full[- ]stack|web|"
    r"application|frontend|front[- ]end)\s+"
    r"(?:engineer|developer|programmer|intern|consultant)\b|"
    r"\b(?:junior|senior|lead)\s+(?:[a-z0-9+#.-]+\s+)?developer\b",
    re.IGNORECASE,
)
_EXPERIENCE_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MINIMUM_YEARS_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
    re.IGNORECASE,
)


def _month_year_index(token: str, today: date = None):
    """Convert a month/year token or Present into a comparable month index."""
    if token.casefold() in {"present", "current", "ongoing"}:
        current = today or date.today()
        return current.year * 12 + current.month - 1

    year_match = re.search(r"\b((?:19|20)\d{2})\b", token)
    if not year_match:
        return None
    month_match = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\b",
        token,
        re.IGNORECASE,
    )
    month = _EXPERIENCE_MONTHS.get(month_match.group(1)[:3].casefold(), 1) if month_match else 1
    return int(year_match.group(1)) * 12 + month - 1


def _extract_professional_software_experience(cv_text: str, today: date = None) -> dict:
    """Calculate non-overlapping months in explicitly titled software-development roles.

    Only entries under an Experience section are considered. Projects, education,
    sales, customer service, and IT support roles are not counted as professional
    software-development employment.
    """
    lines = cv_text.splitlines()
    section_start = next(
        (
            index for index, line in enumerate(lines)
            if _EXPERIENCE_SECTION_HEADING_PATTERN.match(line.strip())
        ),
        None,
    )
    if section_start is None:
        return {"months": 0, "role_periods": []}

    section_end = next(
        (
            index for index in range(section_start + 1, len(lines))
            if _EXPERIENCE_SECTION_END_PATTERN.match(lines[index].strip())
        ),
        len(lines),
    )
    section_lines = lines[section_start + 1:section_end]
    section_text = "\n".join(section_lines)
    intervals = []
    role_periods = []

    for match in _EDUCATION_DATE_RANGE_PATTERN.finditer(section_text):
        line_index = section_text.count("\n", 0, match.start())
        context_lines = section_lines[max(0, line_index - 3):line_index + 1]
        role_context = " ".join(line.strip() for line in context_lines if line.strip())

        # Bind each date range to the nearest preceding role title. Stop at
        # the previous date range so a nearby earlier Software Developer title
        # cannot cause a subsequent Service Desk/Sales role to be counted.
        role_line = section_lines[line_index]
        role_match = _SOFTWARE_ROLE_PATTERN.search(role_line)
        if not role_match:
            lower_bound = max(0, line_index - 3)
            for previous_index in range(line_index - 1, lower_bound - 1, -1):
                previous_line = section_lines[previous_index]
                if _EDUCATION_DATE_RANGE_PATTERN.search(previous_line):
                    break
                role_match = _SOFTWARE_ROLE_PATTERN.search(previous_line)
                if role_match:
                    role_line = previous_line
                    break
        if not role_match:
            continue
        # Internships are relevant practical exposure but are not counted as
        # regular professional experience for a stated professional-years minimum.
        if re.search(r"\b(intern|internship|trainee)\b", role_line, re.IGNORECASE):
            continue

        start_index = _month_year_index(match.group("start"), today)
        end_index = _month_year_index(match.group("end"), today)
        if start_index is None or end_index is None or end_index < start_index:
            continue

        intervals.append((start_index, end_index))
        role_periods.append({
            "role": role_match.group(0),
            "date_range": match.group(0),
            "source_context": role_context,
        })

    if not intervals:
        return {"months": 0, "role_periods": []}

    # Merge overlapping employment periods so concurrent roles are not double-counted.
    merged = []
    for start_index, end_index in sorted(intervals):
        # Employment date ranges are normally inclusive at month precision.
        # Adjacent ranges (e.g. Feb–Apr and May–Jul) are continuous employment.
        if not merged or start_index > merged[-1][1] + 1:
            merged.append([start_index, end_index])
        else:
            merged[-1][1] = max(merged[-1][1], end_index)

    total_months = sum(end_index - start_index + 1 for start_index, end_index in merged)
    return {"months": total_months, "role_periods": role_periods}


def _minimum_experience_years(requirement_text: str):
    """Return a stated minimum years threshold, if one is present."""
    match = _MINIMUM_YEARS_PATTERN.search(requirement_text or "")
    return float(match.group(1)) if match else None


def _is_professional_software_experience_requirement(requirement_text: str) -> bool:
    text = (requirement_text or "").casefold()
    return (
        _minimum_experience_years(text) is not None
        and "experience" in text
        and ("software development" in text or "software engineering" in text)
    )


def _build_professional_experience_evidence(cv_text: str) -> dict:
    """Create transparent calculated evidence from role titles and employment dates."""
    summary = _extract_professional_software_experience(cv_text)
    months = summary["months"]
    years = months / 12
    periods = "; ".join(
        f"{item['role']} — {item['date_range']}"
        for item in summary["role_periods"]
    )
    excerpt = (
        f"Calculated professional software-development experience: {months} months "
        f"({years:.2f} years), based only on explicitly titled, dated software roles "
        f"under the CV's Experience section. "
        f"Counted roles: {periods or 'no qualifying dated software-development roles identified'}."
    )
    return {
        "text": excerpt,
        "quote": excerpt,
        "label": "Calculated professional experience from role titles and dates",
        "type": "calculated_experience_duration",
        "evidence_type": "calculated_experience_duration",
        "entities": [],
        "experience_months": months,
        "experience_role_periods": summary["role_periods"],
    }


def _education_associated_date_range(text: str, anchor_start: int, anchor_end: int):
    """Find the date range most likely to belong to one education entry."""
    context_start = max(0, anchor_start - 150)
    context_end = min(len(text), anchor_end + 150)
    ranges = [
        match for match in _EDUCATION_DATE_RANGE_PATTERN.finditer(text)
        if match.end() >= context_start and match.start() <= context_end
    ]
    if not ranges:
        return None

    # Prefer the date range following this entry. This matters when an ongoing
    # master's programme and a completed bachelor's programme appear together.
    following = [
        match for match in ranges
        if anchor_end <= match.start() <= anchor_end + 180
    ]
    preceding = [
        match for match in ranges
        if anchor_start - 180 <= match.end() <= anchor_start
    ]
    if following:
        return min(following, key=lambda match: match.start() - anchor_end)
    if preceding:
        return max(preceding, key=lambda match: match.end())
    return min(
        ranges,
        key=lambda match: min(
            abs(anchor_start - match.end()),
            abs(match.start() - anchor_end),
        ),
    )


def _education_completion_status(text: str, anchor_start: int, anchor_end: int):
    """Return True for completed, False for in-progress, or None if unproven.

    Only dates and completion wording close to the specific education entry are
    considered. This avoids treating a current master's programme as the status
    of a separate, completed bachelor's programme in the same CV excerpt.
    """
    context_start = max(0, anchor_start - 150)
    context_end = min(len(text), anchor_end + 150)
    nearby = text[context_start:context_end]
    associated = _education_associated_date_range(text, anchor_start, anchor_end)
    if associated is not None:
        if associated.group("end").casefold() in {"present", "current", "ongoing"}:
            return False
        return True

    if _EDUCATION_IN_PROGRESS_PATTERN.search(nearby):
        return False
    if _EDUCATION_COMPLETED_PATTERN.search(nearby):
        return True
    return None


def _education_programme_duration_months(text: str, anchor_start: int, anchor_end: int) -> int:
    """Return the duration of a dated education entry, or zero when unproven."""
    associated = _education_associated_date_range(text, anchor_start, anchor_end)
    if associated is None or associated.group("end").casefold() in {
        "present", "current", "ongoing"
    }:
        return 0
    start_index = _month_year_index(associated.group("start"))
    end_index = _month_year_index(associated.group("end"))
    if start_index is None or end_index is None or end_index < start_index:
        return 0
    return end_index - start_index + 1


def _has_completed_relevant_university_study(text: str, requirement_text: str) -> bool:
    """Infer bachelor-level study only from a completed, relevant long-cycle programme.

    An omitted award label may be inferred when the CV identifies a university-
    linked programme in a requested field, with a completed date range of at
    least three academic years. A short course or ongoing master's programme
    is not treated as a completed bachelor's qualification.
    """
    field_clause = re.search(
        r"\bdegree\b\s+in\s+(.+?)(?:\s*,?\s+or equivalent\b|$)",
        requirement_text,
        re.IGNORECASE,
    )
    if not field_clause:
        return False

    target_fields = [
        re.sub(r"^(?:a|an)\s+", "", field.strip())
        for field in re.split(r",|\bor\b", field_clause.group(1), flags=re.IGNORECASE)
        if field.strip() and not re.search(r"\b(?:related|relevant)\s+field\b", field, re.IGNORECASE)
    ]
    engineering_requested = any(
        "engineering" in field.casefold() for field in target_fields
    )

    # First accept an exact requested field in a university-linked programme,
    # but still require enough dated study to support a bachelor's-level inference.
    for field in target_fields:
        match = re.search(rf"\b{re.escape(field)}\b", text, re.IGNORECASE)
        if not match:
            continue
        nearby = text[max(0, match.start() - 180):min(len(text), match.end() + 180)]
        if not re.search(
            r"\b(faculty|university|college|institute|school)\b",
            nearby,
            re.IGNORECASE,
        ):
            continue
        if (
            _education_completion_status(text, match.start(), match.end()) is True
            and _education_programme_duration_months(text, match.start(), match.end()) >= 34
        ):
            return True

    # Some engineering bachelor's programmes are named after their discipline
    # (e.g. Microelectronics) rather than containing the literal word
    # "Engineering". Match the programme title, not a faculty name alone.
    if engineering_requested:
        offset = 0
        for line in text.splitlines():
            line_match = _RELATED_ENGINEERING_PROGRAM_PATTERN.search(line)
            is_institution_line = re.search(
                r"\b(faculty|university|college|institute|school)\b",
                line,
                re.IGNORECASE,
            )
            if not line_match or is_institution_line:
                offset += len(line) + 1
                continue
            anchor_start = offset + line_match.start()
            anchor_end = offset + line_match.end()
            nearby = text[max(0, anchor_start - 180):min(len(text), anchor_end + 180)]
            has_institution_context = bool(re.search(
                r"\b(faculty|university|college|institute|school)\b",
                nearby,
                re.IGNORECASE,
            ))
            if (
                has_institution_context
                and _education_completion_status(text, anchor_start, anchor_end) is True
                and _education_programme_duration_months(text, anchor_start, anchor_end) >= 34
            ):
                return True
            offset += len(line) + 1
    return False

def _evidence_support_level(requirement_text: str, evidence: dict) -> str:
    """Return direct, contextual, or none using source-grounded task evidence.

    Contextual evidence can support a partial match, never a full match by itself.
    The rules mirror the evidence distinctions used by the Ollama prototype.
    """
    requirement = requirement_text.casefold()
    quote = (evidence.get("quote") or evidence.get("text") or "").casefold()
    label = (evidence.get("label") or "").casefold()
    text = f"{label} {quote}"

    def has(patterns) -> bool:
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)

    if re.search(r"\b(collaborat\w*|teamwork|cross[- ]functional)\b", requirement):
        team_action = has((
            r"\b(collaborat(?:e|es|ed|ing)|teamwork|worked in a team|team-based|"
            r"shared tasks|regular feedback|jointly worked)\b",
        ))
        if team_action:
            named_groups = [
                group for group in (
                    "product management", "qa", "devops", "engineering teams"
                )
                if re.search(rf"\b{re.escape(group)}\b", requirement)
            ]
            if not named_groups:
                return "direct"  # the ad names no particular teams
            if all(
                re.search(rf"\b{re.escape(group)}\b", quote)
                for group in named_groups
            ):
                return "direct"
            return "contextual"

    if re.search(r"\b(problem[- ]solving|analytical|debugging)\b", requirement):
        problem_action = has((
            r"\b(debug(?:ged|ging)?|troubleshoot(?:ed|ing)?|diagnos(?:ed|ing)|"
            r"investigat(?:ed|ing)|analy[sz](?:ed|ing)|identified|resolved|fixed)\b",
        ))
        concrete_problem = has((
            r"\b(bugs?|defects?|errors?|incidents?|root causes?|technical issues?|"
            r"performance issues?|failures?)\b",
        ))
        if problem_action and concrete_problem:
            return (
                "direct" if evidence.get("evidence_type") == "action_statement"
                else "contextual"
            )
        if problem_action or has((r"\b(problem[- ]solving|analytical|debugging)\b",)):
            return "contextual"
        return "none"

    # A degree is a factual qualification, not an action statement. It can be
    # established by an education entry even when CV extraction classifies the
    # excerpt as ordinary context rather than an action_statement.
    bachelor_requirement = bool(re.search(
        r"\b(?:bachelor'?s|baccalaureate)\s+degree\b",
        requirement,
    ))
    if bachelor_requirement:
        degree_match = re.search(
            r"\b(?:bachelor(?:'s)?|baccalaureate)\b",
            quote,
        )
        field_clause = re.search(
            r"\bdegree\b\s+in\s+(.+?)(?:\s*,?\s+or equivalent\b|$)",
            requirement,
        )
        target_fields = []
        if field_clause:
            for field in re.split(r",|\bor\b", field_clause.group(1)):
                normalized_field = re.sub(r"^(?:a|an)\s+", "", field.strip())
                if normalized_field and not re.search(
                    r"\b(?:related|relevant)\s+field\b",
                    normalized_field,
                ):
                    target_fields.append(normalized_field)

        matching_field = next(
            (
                match for field in target_fields
                if (match := re.search(rf"\b{re.escape(field)}\b", quote, re.IGNORECASE))
            ),
            None,
        )
        if degree_match and (not target_fields or matching_field):
            anchor = matching_field or degree_match
            completion_status = _education_completion_status(
                quote, anchor.start(), anchor.end()
            )
            # A matching bachelor credential without proof that the programme
            # ended is contextual, not a completed qualification.
            return "direct" if completion_status is True else "contextual"

        if degree_match:
            # The CV names a bachelor's degree, but not a requested discipline.
            return "contextual"

        if _has_completed_relevant_university_study(quote, requirement):
            # A clearly identified, completed relevant university faculty
            # programme is accepted as inferred bachelor's-level evidence.
            # Keep this distinct from an explicitly named degree.
            return "inferred"
        return "none"

    if re.search(r"\benglish\b|language proficiency", requirement):
        explicitly_named = bool(re.search(r"\benglish\b", quote))
        explicit_level = has((
            r"\b(native|fluent|proficient|advanced|intermediate|basic)\b",
            r"\b(a[12]|b[12]|c[12])\b",
            r"\b(speak|spoken|speaking|write|written|writing)\b",
            r"\b(level|proficiency)\b",
        ))
        if explicitly_named and explicit_level:
            return "direct"
        if evidence.get("evidence_type") == "language_context" or evidence.get("is_english_writing_sample"):
            return "contextual"
        return "none"

    if "pressure" in requirement or "fast-paced" in requirement:
        return "direct" if has((
            r"\b(under pressure|high[- ]pressure|fast[- ]paced|tight deadlines?)\b",
            r"\b(manag(ed|ing) multiple priorities|multiple competing priorities)\b",
            r"\b(urgent requests|time[- ]critical|high[- ]volume environment)\b",
        )) else "none"

    if (
        "audio visual" in requirement
        or "audiovisual" in requirement
        or "video conference" in requirement
        or "video conferencing" in requirement
        or "video and audio" in requirement
    ):
        av_mention = has((
            r"\b(audio[- ]visual|a/v|av equipment|video[- ]conferenc(?:e|ing)s?)\b",
            r"\b(projector|microphone|display setup|sound system|conference room "
            r"(?:av )?(?:equipment|system|setup|hardware))\b",
        ))
        # Keep the activity and AV object close together. A CV paragraph that
        # separately mentions "managed a team" and "conference room" should
        # not become proof of AV support.
        av_action = (
            r"\b(set ?up|configured|programmed|tested|monitored|operated|supported|"
            r"troubleshot|installed|maintained|prepared|provided|coordinated|managed)\b"
        )
        av_object = (
            r"\b(audio[- ]visual|a/v|av equipment|video[- ]conferenc(?:e|ing)s?|"
            r"projectors?|microphones?|speakers?|display setup|sound system|"
            r"conference room (?:av )?(?:equipment|system|setup|hardware))\b"
        )
        av_task = bool(
            re.search(
                rf"(?:{av_action})[^.!?;]{{0,60}}(?:{av_object})|"
                rf"(?:{av_object})[^.!?;]{{0,60}}(?:{av_action})",
                text,
                re.IGNORECASE,
            )
        )
        if av_mention and av_task:
            return "direct"
        if av_mention and evidence.get("evidence_type") in (
            "skills_list", "experience_context", "context_window"
        ):
            return "contextual"
        return "none"

    if "network" in requirement:
        network_mention = has((
            r"\b(networking|computer network|tcp/?ip|dns|dhcp|router|switch|lan|wan)\b",
            r"\b(firewall|vpn|subnet|ethernet|wi[ -]?fi|wireless|osi model|network connectivity)\b",
        ))
        network_action = (
            r"\b(configur(?:e|es|ed|ing)|administer(?:s|ed|ing)|troubleshoot(?:s|ed|ing)?|"
            r"diagnos(?:e|es|ed|ing)|monitor(?:s|ed|ing)?|manag(?:e|es|ed|ing)|"
            r"maintain(?:s|ed|ing)?|install(?:s|ed|ing)?|secur(?:e|es|ed|ing)|"
            r"design(?:s|ed|ing)|deploy(?:s|ed|ing)|set ?up)\b"
        )
        network_object = (
            r"\b(tcp/?ip|dns|dhcp|routers?|switches|lan|wan|firewalls?|vpns?|"
            r"subnets?|ethernet|wi[ -]?fi|wireless|osi model|network connectivity)\b"
        )
        network_task = bool(
            re.search(
                rf"(?:{network_action})[^.!?;]{{0,80}}(?:{network_object})|"
                rf"(?:{network_object})[^.!?;]{{0,80}}(?:{network_action})",
                text,
                re.IGNORECASE,
            )
        )
        if network_task:
            return "direct"
        if network_mention and evidence.get("evidence_type") in (
            "skills_list", "experience_context", "context_window"
        ):
            return "contextual"
        return "none"

    if "mailbox" in requirement or "ola" in requirement or "sla" in requirement:
        service_level_mention = has((
            r"\b(shared )?mailboxes?\b|\b(?:ola|sla)s?\b|"
            r"\bservice level agreements?\b|\bservice levels?\b",
        ))
        service_level_action = (
            r"\b(manag(?:e|es|ed|ing)|monitor(?:s|ed|ing)?|track(?:s|ed|ing)?|"
            r"follow(?:s|ed|ing)?|maintain(?:s|ed|ing)?|review(?:s|ed|ing)?|"
            r"administer(?:s|ed|ing)?|measur(?:e|es|ed|ing))\b"
        )
        service_level_object = (
            r"\b(shared )?mailboxes?\b|\b(?:ola|sla)s?\b|"
            r"\bservice level agreements?\b|\bservice levels?\b"
        )
        # Group each alternative explicitly. Without these non-capturing
        # groups, the regex alternation can match an object mention alone.
        service_level_activity = bool(
            re.search(
                rf"(?:{service_level_action})[^.!?;]{{0,60}}(?:{service_level_object})|"
                rf"(?:{service_level_object})[^.!?;]{{0,60}}(?:{service_level_action})",
                text,
                re.IGNORECASE,
            )
        )
        if service_level_mention and service_level_activity:
            return "direct"
        if service_level_mention and evidence.get("evidence_type") in (
            "skills_list", "experience_context", "context_window"
        ):
            return "contextual"
        return "none"

    incident_logging_present = has((
        r"\b(record(?:ed|ing)?|log(?:ged|ging)?|track(?:ed|ing)?)\b.{0,40}\bincidents?\b",
        r"\b(incident log(?:ging)?|logged incidents?|tracked incidents?|service tickets?|"
        r"support tickets?|ticketing system|service requests?)\b",
    ))

    if any(term in requirement for term in ("incident", "service request", "logging", "tracking")):
        if incident_logging_present:
            if "troubleshoot" in requirement or "support environment" in requirement:
                support_environment = has((
                    r"\b(service desk|help desk|technical support|it support|user support|customer support)\b",
                    r"\b(incident management|support tickets?|support environment|helpdesk)\b",
                ))
                troubleshooting_task = has((
                    r"\b(troubleshoot(?:ing|ed)?|diagnos(?:ed|ing|is)|automated system diagnostics)\b",
                    r"\b(resolved|investigated)\b.{0,60}\b(technical )?(?:issues|incidents|tickets)\b",
                ))
                return "direct" if support_environment and troubleshooting_task else "contextual"
            return "direct"

    # Software-engineering production troubleshooting should not require an
    # IT help-desk label. The task and the production environment are the
    # relevant evidence for this qualification.
    if "troubleshoot" in requirement and "production" in requirement:
        production_environment = has((r"\bproduction\b",))
        staging_environment = has((r"\bstaging\b",))
        troubleshooting_action = has((
            r"\b(troubleshoot(?:s|ed|ing)?|investigat(?:e|es|ed|ing)|"
            r"debug(?:s|ged|ging)?|diagnos(?:e|es|ed|ing)|root cause)\b",
        ))
        if production_environment and troubleshooting_action:
            return "direct"
        if troubleshooting_action and (staging_environment or not production_environment):
            # General/support or staging troubleshooting is transferable,
            # but it does not establish experience in production.
            return "contextual"
        return "none"

    if "troubleshoot" in requirement or "support environment" in requirement:
        support_environment = has((
            r"\b(service desk|help desk|technical support|it support|user support|customer support)\b",
            r"\b(incident management|support tickets?|support environment|helpdesk)\b",
        ))
        troubleshooting_task = has((
            r"\b(troubleshoot(?:ing|ed)?|diagnos(?:ed|ing|is)|automated system diagnostics)\b",
            r"\b(resolved|investigated)\b.{0,60}\b(technical )?(?:issues|incidents|tickets)\b",
        ))
        if support_environment and troubleshooting_task:
            # A combined incident/troubleshooting criterion is complete only
            # when the CV also demonstrates incident or ticket logging.
            if "incident" in requirement and not incident_logging_present:
                return "contextual"
            return "direct"
        if support_environment:
            return "contextual"
        if has((
            r"\b(troubleshoot(?:ing|ed)?|diagnos(?:ed|ing|is)|debug(?:ged|ging)?)\b",
            r"\b(fixed (?:software )?bugs?|resolved (?:software )?(?:issues?|bugs?|errors?)|"
            r"investigated (?:software )?(?:issues?|bugs?|errors?))\b",
        )):
            return "contextual"
        return "none"

    if (
        "speak" in requirement
        or "communication" in requirement
        or "communicat" in requirement
        or "end-user" in requirement
        or "end user" in requirement
        or "point of contact" in requirement
        or "first-line support" in requirement
    ):
        # Generic "communication" or "presented" wording is not proof of
        # user-facing support. Require a named audience or a concrete user
        # assistance interaction.
        if has((
            r"\bcommunicat(?:ed|ing)\s+(?:directly\s+)?with\s+(?:end[- ]?users?|users?|customers?|clients?)\b",
            r"\binteract(?:ed|ing)\s+with\s+(?:end[- ]?users?|users?|customers?|clients?)\b",
            r"\b(taught|teaching|advised|assisted|supported|helped|served)\s+"
            r"(?:students|customers|clients|users|end[- ]?users)\b",
            r"\b(handled|answered|resolved|processed)\s+(?:customer|client|user|end[- ]?user)\s+"
            r"(?:questions|inquiries|calls|requests|issues|tickets)\b",
            r"\bprovided\s+(?:technical\s+)?(?:support|assistance|guidance)\s+to\s+"
            r"(?:users|customers|clients|end[- ]?users)\b",
        )):
            return "direct"
        if has((
            r"\b(business )?sales advisor\b",
            r"\bsales (?:representative|consultant|associate)\b",
            r"\bbrand ambassador\b",
            r"\bcustomer service (?:advisor|representative|agent|associate)\b",
            r"\b(client advisor|account manager|account executive)\b",
            r"\b(teacher|tutor|instructor|trainer|lecturer|educator)\b",
            r"\bretail associate\b",
            r"\b(service desk|help desk|helpdesk) analyst\b",
            r"\bit support (?:analyst|specialist|assistant|technician)\b",
            r"\btechnical support (?:analyst|specialist|assistant|technician)\b",
        )):
            return "contextual"
        # Generic technical support is direct only when the excerpt describes
        # the support activity, not merely a role title containing "support".
        if has((
            r"\b(technical support|it support|service desk|help desk|helpdesk)\b",
        )) and has((
            r"\b(assisted|supported|resolved|handled|responded to|helped)\b",
        )):
            return "direct"
        return "none"

    return "none"



def _extract_phone_number(text: str) -> str:
    """Extract Romanian mobile numbers even when digits are separated by spaces."""
    pattern = re.compile(
        r"(?<!\d)(?:\+40|0040)?[\s().-]*0?[237](?:[\s().-]*\d){8}(?!\d)"
    )
    match = pattern.search(text)
    if not match:
        return "Unspecified"

    raw = match.group(0).strip()
    compact = re.sub(r"[^\d+]", "", raw)
    if compact.startswith("0040"):
        return "+40" + compact[4:]
    if compact.startswith("+40"):
        return compact
    digits = compact
    if digits.startswith("40") and len(digits) == 11:
        return "+" + digits
    if len(digits) == 9 and digits[0] in "237":
        return "0" + digits
    return digits


def _extract_candidate_name(lines: List[str]) -> str:
    """Choose a plausible name from the opening CV lines, skipping headers/contact lines."""
    ignored_exact = {
        "resume", "curriculum vitae", "cv", "personal details", "contact",
        "contact details", "profile", "about me",
    }
    for line in lines[:8]:
        candidate = re.sub(r"\s+", " ", line).strip(" |•·")
        lowered = candidate.casefold()
        if not candidate or lowered in ignored_exact:
            continue
        if re.search(r"@|https?://|www\.|linkedin|github|portfolio", lowered):
            continue
        if re.search(r"\+?\d[\d\s().-]{7,}", candidate):
            continue
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'’-]*", candidate)
        if 2 <= len(words) <= 4 and not re.search(r"[:/]", candidate):
            return candidate[:255]
    return lines[0][:255] if lines else "Unknown Candidate"


def extract_candidate_info(cv_text: str) -> dict:
    email_match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", cv_text)
    lines = [line.strip() for line in cv_text.split("\n") if line.strip()]
    return {
        "full_name": _extract_candidate_name(lines),
        "email": email_match.group(0).casefold() if email_match else "Unspecified",
        "phone": _extract_phone_number(cv_text),
    }