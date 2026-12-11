import fitz
import re
import unicodedata
from datetime import date
from typing import Dict, List, Tuple
from sentence_transformers import SentenceTransformer, util
from gliner import GLiNER

print("[NLP] Loading semantic similarity model...")
embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

print("[NLP] Loading GLiNER zero-shot extraction model...")
ner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

ENTITY_LABELS = [
    "technical skill", "soft skill", "software", "tool",
    "language", "certification", "methodology", "job responsibility",
    "work experience", "qualification"
]

# These identify employer-provided compensation/perks, not candidate criteria.
# This is deliberately separate from the skill/entity vocabulary.
EMPLOYER_BENEFIT_CUES = (
    "retail voucher", "voucher", "reimburse", "reimbursement",
    "tuition fee", "dedicated training department", "benefits package",
    "employee benefits", "health insurance", "meal ticket", "meal voucher",
    "salary", "compensation", "pay range", "annual leave", "paid leave",
    "pension contribution", "staff discount", "employee discount"
)

# These describe the posting rather than a candidate capability to be scored.
JOB_SECTION_HEADING_PATTERN = re.compile(
    r"^(?:qualifications?|experience|responsibilities|requirements|"
    r"desired qualifications?|preferred qualifications?|minimum qualifications?|"
    r"required qualifications?|nice[- ]to[- ]have|"
    r"ideal candidate profiles?(?:,\s*talents?)?(?:,\s*and\s*desired qualifications?)?|"
    r"core functions|what you(?:'|’)ll do|what you bring|"
    r"about\s+(?:us|\w+(?:\s+\w+)?)|what we offer|we offer|benefits|perks|compensation|"
    r"support you(?:'|’)ll have|role overview|key responsibilities|"
    r"skills\s*(?:&|and)\s*experience|your tasks|diversity\s*(?:&|and)\s*inclusion|"
    r"oferta noastr\w+(?:\s+what we offer)?|why\s+[^?]{1,40}\?|"
    r"you can be a perfect match to our team if you have|these should spark your interest|"
    r"your profile|role and responsibilities)"
    r"\s*[:\-–—]?$",
    re.IGNORECASE,
)
JOB_INTRO_PATTERN = re.compile(
    r"^we are looking for\b.*\bto join\b",
    re.IGNORECASE,
)
JOB_POST_CONTEXT_PATTERNS = (
    re.compile(
        r"^here are the core functions, responsibilities, and expectations for this role\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^this is a full[- ]time\b.*\bremote position\b",
        re.IGNORECASE,
    ),
)

QUALIFICATION_CUES = (
    "experience", "knowledge", "ability", "understanding", "proficient",
    "proficiency", "familiar", "degree", "certification", "qualification",
    "spoken and written", "language skills"
)

RESPONSIBILITY_CUES = (
    "provide", "provides", "provided", "providing", "act as", "record",
    "records", "recording", "log", "logging", "track", "tracking",
    "troubleshoot", "troubleshooting", "manage", "manages", "maintain",
    "maintains", "assist", "assists", "monitor", "monitors", "support",
    "supports", "ensure", "ensures", "resolve", "resolves", "handle",
    "handles", "coordinate", "coordinates", "deliver", "delivers",
    "administer", "administers", "build", "builds", "enhance", "enhances",
    "design", "designs", "develop", "develops", "implement", "implements",
    "contribute", "contributes", "participate", "participates", "collaborate",
    "collaborates", "write", "writes", "integrate", "integrates"
)

ACTION_CUES = (
    # Past-tense verbs commonly used in CVs.
    "developed", "built", "created", "designed", "implemented", "provided",
    "supported", "managed", "maintained", "troubleshot", "resolved",
    "assisted", "coordinated", "recorded", "monitored", "tested",
    "documented", "handled", "worked", "collaborated", "contributed",
    "delivered", "configured", "installed", "diagnosed", "helped",
    "improved", "deployed", "analysed", "analyzed", "executed", "performed",
    "conducted", "participated", "investigated", "reviewed", "validated",
    # Present-tense / base forms are common in current-role CV bullets.
    "develop", "build", "create", "design", "implement", "provide",
    "support", "manage", "maintain", "troubleshoot", "resolve",
    "assist", "coordinate", "record", "monitor", "test",
    "document", "handle", "work", "collaborate", "contribute",
    "deliver", "configure", "install", "diagnose", "help",
    "improve", "deploy", "analyse", "analyze", "execute", "perform",
    "conduct", "participate", "investigate", "review", "validate",
    "write", "produce", "integrate", "use"
)
_ACTION_CUE_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(cue) for cue in ACTION_CUES) + r")\b",
    re.IGNORECASE,
)
_COMPONENT_ACTION_GERUND_PATTERN = re.compile(
    r"^(?:building|enhancing|developing|designing|implementing|maintaining|"
    r"integrating|writing|producing|participating|contributing|collaborating|"
    r"managing|monitoring|supporting|providing|resolving|investigating|"
    r"creating|deploying|configuring|assisting|performing|conducting|"
    r"reviewing|validating|improving)\b",
    re.IGNORECASE,
)


def _has_action_cue(text: str) -> bool:
    """Recognize action verbs as whole words in both current and past tense."""
    return bool(_ACTION_CUE_PATTERN.search(text))

NICE_TO_HAVE_PATTERN = re.compile(
    r"nice to have|\bbonus\b|\boptional\b|would be a plus",
    re.IGNORECASE
)
PREFERRED_PATTERN = re.compile(
    r"\b(?:preferred|desirable|advantage|ideally|recommended)\b",
    re.IGNORECASE
)
REQUIRED_PATTERN = re.compile(
    r"\b(?:must|required|essential|mandatory|minimum)\b|"
    r"we require|you are required",
    re.IGNORECASE
)

# Keep the same priority model as the Ollama prototype so the two approaches
# can be compared on the same weighted scale.
PRIORITY_WEIGHTS = {
    "required": 3.0,
    "preferred": 1.5,
    "nice_to_have": 1.0,
    "unspecified": 1.5,
}


# Headings are often pasted inline ("... skills. Ideal Candidate Profiles, Talents, and
# Desired Qualifications: Experience with ..."). Put each on its own line so that the
# section it opens can be tracked and applied to the statements that follow it.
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


def _unique_entities(text: str) -> List[dict]:
    if not text.strip():
        return []
    try:
        raw = ner_model.predict_entities(text, ENTITY_LABELS, threshold=0.40)
    except Exception as exc:
        print(f"[NLP] GLiNER extraction warning: {exc}")
        return []
    results, seen = [], set()
    for item in raw:
        value = item.get("text", "").strip()
        label = item.get("label", "other")
        key = (value.casefold(), label)
        if value and key not in seen:
            seen.add(key)
            results.append({
                "text": value,
                "type": label,
                "start": item.get("start"),
                "end": item.get("end")
            })
    return results


def _is_employer_benefit(text: str) -> bool:
    lowered = text.casefold()
    return any(cue in lowered for cue in EMPLOYER_BENEFIT_CUES)


_JOB_METADATA_PATTERN = re.compile(
    r"^(?:company|department|reports to|compensation|location|salary|job type|employment type|industry)\s*:",
    re.IGNORECASE,
)
_EMPLOYER_VOICE_PATTERN = re.compile(
    r"^(?:we|our)\b|[,;]\s*(?:and\s+)?we\b|\bour (?:job|mission|vision|company|team|people|culture|goal)\b|"
    r"\bwe (?:are|have|offer|specialise|specialize|test|simulate|save|blend|innovate|encourage|welcome|"
    r"support|provide|collaborate|would)\b",
    re.IGNORECASE,
)
_COMPANY_FACT_PATTERN = re.compile(
    r"\b(?:headquartered in|employees in more than|generated sales of|spin-off in)\b|"
    r"^(?:a mentor will|the goal is|our goal)\b",
    re.IGNORECASE,
)
_SLOGAN_PATTERN = re.compile(r"^(?:join|ready to|make it yours|own what|your journey)\b", re.IGNORECASE)


def _job_exclusion_reason(text: str):
    """Return why a job-ad sentence is not a candidate-scoring criterion."""
    normalized = re.sub(r"\s+", " ", text).strip()
    lowered = normalized.casefold()

    if JOB_SECTION_HEADING_PATTERN.fullmatch(normalized):
        return "Section heading; it does not define an assessable candidate criterion."

    if re.match(r"^this role involves\b", lowered):
        return (
            "High-level role summary; specific responsibilities and qualifications are scored separately "
            "to avoid counting the same work more than once."
        )
    if re.match(r"^the [\w\s()+#/.-]{3,80}?\s+will contribute to\b", lowered) or re.match(
        r"^the ideal candidate is\b", lowered
    ):
        return (
            "High-level role summary; the specific responsibilities and qualifications "
            "are scored separately."
        )
    if _JOB_METADATA_PATTERN.match(normalized):
        return "Job metadata (company, department, location, pay); not a candidate capability."
    if (
        len(normalized.split()) <= 45  # a long unpunctuated run is a list, not one company sentence
        and _EMPLOYER_VOICE_PATTERN.search(normalized)
        and not re.search(r"\b(?:required|degree|years? of experience)\b", lowered)
    ):
        return "Employer self-description (first-person company voice); not a candidate requirement."
    if _COMPANY_FACT_PATTERN.search(lowered):
        return "Company fact; not a candidate requirement."
    if normalized.endswith(("?", "!")) or _SLOGAN_PATTERN.match(normalized):
        return "Question or slogan; not a candidate requirement."
    if _is_employer_benefit(normalized):
        if re.search(r"\b(compensation|salary|pay range)\b", lowered):
            return "Compensation information; it must not affect candidate compatibility."
        return "Employer-provided benefit; it is not a candidate qualification or responsibility."
    if JOB_INTRO_PATTERN.search(lowered) and not re.search(
        r"\b(experience|knowledge|ability|required|must|proficient|proficiency)\b",
        lowered,
    ):
        return "Role-introduction text; it does not state a candidate requirement."
    if any(pattern.search(lowered) for pattern in JOB_POST_CONTEXT_PATTERNS):
        return "Job-posting context or metadata; it is not a candidate capability."
    return None


def _category(text: str, entities: List[dict]) -> str:
    lowered = text.casefold()
    labels = [entity["type"] for entity in entities]

    # GLiNER's "language" entity label also covers programming languages such
    # as Java. Require natural-language context before creating that criterion.
    spoken_language_context = bool(re.search(
        r"\b(spoken|speaking|written|writing|verbal|fluent|fluency|native|"
        r"language proficiency|language skills|proficiency|proficient)\b",
        lowered,
    ))
    has_language_entity = "language" in labels
    has_cefr_level = bool(re.search(r"\b(?:a[12]|b[12]|c[12])\b", lowered))
    if re.search(r"\benglish\b", lowered) or (
        has_language_entity and (spoken_language_context or has_cefr_level)
    ):
        return "language"

    if "soft skill" in labels or any(
        cue in lowered for cue in ("work under pressure", "communication skills", "interpersonal skills")
    ):
        return "soft skill"
    if "certification" in labels or "qualification" in labels:
        return "qualification"
    if any(label in labels for label in ("technical skill", "software", "tool", "methodology", "language")):
        return "technical skill"
    if any(cue in lowered for cue in QUALIFICATION_CUES):
        return "qualification"
    return "job criterion"


def _criterion_type(text: str, category: str) -> str:
    lowered = text.casefold()
    # Explicit qualification wording takes precedence over action-like words.
    # For example, "troubleshooting experience" is a qualification, while
    # "you will troubleshoot..." is a job responsibility.
    if any(cue in lowered for cue in QUALIFICATION_CUES):
        return "qualification"
    if any(cue in lowered for cue in RESPONSIBILITY_CUES):
        return "responsibility"
    if category in ("language", "soft skill", "qualification", "technical skill"):
        return "qualification"
    return "job criterion"


def _priority(text: str, criterion_type: str, section: str = None) -> Tuple[str, str]:
    outside = re.sub(r"\([^)]*\)", " ", text)
    if NICE_TO_HAVE_PATTERN.search(outside):
        return "nice_to_have", "explicit wording"
    if PREFERRED_PATTERN.search(outside):
        return "preferred", "explicit wording"
    if REQUIRED_PATTERN.search(text):
        return "required", "explicit wording"

    # A statement listed under a "desired / ideal candidate" heading is not a hard
    # requirement, even if it uses qualification wording such as "Experience with...".
    if section == "desired":
        return "preferred", "listed under a desired-qualifications heading"

    # Core imperative duties are treated as expected responsibilities, not
    # because a skill keyword appears in the advert, but because the posting
    # directly instructs the holder of the role to perform the task.
    if re.match(
        r"^\s*(?:you will|act as|provide|record|attempt to resolve|build|enhance|design|develop|"
        r"implement|contribute|participate|collaborate|write|integrate|maintain|troubleshoot)\b",
        text,
        re.IGNORECASE,
    ) or re.search(
        r"\bwill\s+(?:contribute|build|enhance|design|develop|implement|participate|collaborate|write|integrate)\b",
        text,
        re.IGNORECASE,
    ):
        return "required", "imperative responsibility wording"

    if criterion_type == "qualification":
        return "required", "inferred from qualification wording"
    return "unspecified", "not stated in the advert"


def _requirement_group_key(requirement: dict) -> str:
    """Group overlapping duties into a small set of assessable job capabilities."""
    text = " ".join((
        requirement.get("requirement", ""),
        requirement.get("source_text", ""),
    )).casefold()
    category = requirement.get("category", "")

    # A stated minimum number of years is a hard, separately scored criterion. It must
    # never be absorbed into a duty group (the word "software" used to pull it into
    # "Troubleshooting and incident management").
    own_text = requirement.get("requirement", "")
    if _minimum_experience_years(own_text) is not None and "experience" in own_text.casefold():
        return "standalone:" + re.sub(r"\W+", " ", own_text.casefold()).strip()

    # Avoid scoring repeated descriptions of the same collaboration and
    # problem-solving capabilities as separate requirements.
    if re.search(r"\b(collaborat\w*|cross[- ]functional)\b", text):
        return "cross_functional_collaboration"
    if re.search(r"\b(problem[- ]solving|analytical skills|debugging skills)\b", text):
        return "problem_solving_and_debugging"

    if category == "language" or re.search(r"\benglish\b|\bspoken and written\b", text):
        return "language"
    if re.search(r"\b(work under pressure|pressure|fast[- ]paced)\b", text):
        return "working_under_pressure"
    if re.search(r"\b(mailbox|olas?|service level agreements?)\b", text) or (
        re.search(r"\bslas?\b", text) and re.search(r"\b(mailbox|queues?|tickets?|incidents?|requests?)\b", text)
    ):
        return "service_level_monitoring"

    # Explicit incident/request logging stays with service-desk incident work,
    # even when the logged request happens to concern a video conference.
    if (
        re.search(r"\b(record|recording|log|logging|tracking|track)\b", text)
        and re.search(r"\b(incidents?|service requests?|tickets?|requests?)\b", text)
    ):
        return "incident_and_troubleshooting"

    if re.search(r"\b(audio[- ]visual|\bav support\b|video conference|video conferencing)\b", text) or (
        "video" in text and "audio" in text
    ):
        return "audiovisual_support"

    # First-contact resolution and room-booking support remain end-user duties.
    if re.search(
        r"\b(end[- ]?users?|point of contact|first[- ]line support|room bookings?|"
        r"users experiencing|user support|first point of contact)\b",
        text,
    ):
        return "end_user_support"

    if re.search(
        r"\b(troubleshoot|incident|hardware|software (?:issues?|problems?|installation)|"
        r"service requests?|support environment)\b",
        text,
    ):
        return "incident_and_troubleshooting"

    return "standalone:" + re.sub(r"\W+", " ", requirement.get("requirement", "").casefold()).strip()

_GROUP_LABELS = {
    "end_user_support": "End-user and first-line support",
    "incident_and_troubleshooting": "Troubleshooting and incident management",
    "audiovisual_support": "Video, audio and audiovisual support",
    "service_level_monitoring": "Mailbox and service-level monitoring",
    "language": "Language proficiency",
    "working_under_pressure": "Working under pressure",
    "cross_functional_collaboration": (
        "Cross-functional collaboration with Product Management, QA, DevOps, and engineering teams"
    ),
    "problem_solving_and_debugging": "Analytical problem-solving and debugging",
}


def _group_job_requirements(requirements: List[dict]) -> List[dict]:
    """Collapse overlapping job duties while retaining every original statement."""
    groups: Dict[str, List[dict]] = {}
    order: List[str] = []
    for requirement in requirements:
        key = _requirement_group_key(requirement)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(requirement)

    grouped = []
    for key in order:
        members = groups[key]
        priorities = [item.get("priority", "unspecified") for item in members]
        if "required" in priorities:
            priority = "required"
        elif "preferred" in priorities:
            priority = "preferred"
        elif "nice_to_have" in priorities:
            priority = "nice_to_have"
        else:
            priority = "unspecified"

        source_details = []
        entities = []
        seen_entities = set()
        for item in members:
            source_details.append({
                "requirement": item["requirement"],
                "source_text": item["source_text"],
                "category": item["category"],
                "criterion_type": item["criterion_type"],
                "priority": item["priority"],
                "entities": item.get("entities", []),
            })
            for entity in item.get("entities", []):
                entity_key = (entity.get("text", "").casefold(), entity.get("type", ""))
                if entity_key not in seen_entities:
                    entities.append(entity)
                    seen_entities.add(entity_key)

        first = members[0]
        if key.startswith("standalone:") or len(members) == 1:
            label = first["requirement"]  # a single statement keeps its own words
        elif key == "cross_functional_collaboration":
            # The old fixed label named Product Management, QA and DevOps in every ad.
            label = max((item["requirement"] for item in members), key=len)
        else:
            label = _GROUP_LABELS[key]

        priority_sources = {item.get("priority_source", "") for item in members}
        grouped.append({
            "requirement": label,
            "category": first.get("category", "job criterion"),
            "criterion_type": (
                "qualification" if all(
                    item.get("criterion_type") == "qualification" for item in members
                ) else "responsibility"
            ),
            "priority": priority,
            "priority_source": (
                next(iter(priority_sources)) if len(priority_sources) == 1
                else "combined from grouped source statements"
            ),
            "entities": entities,
            "source_text": " | ".join(item["source_text"] for item in members),
            "source_statements": [item["source_text"] for item in members],
            "source_details": source_details,
            "group_key": key,
        })
    return grouped


_EMPLOYER_ACRONYM_PATTERN = re.compile(
    r"\b[A-Z][\w&-]+(?:\s+[A-Z][\w&-]+){1,4}\s*\(([A-Z][A-Z0-9]{1,7})\)"
)


def _employer_specific_terms(job_description: str) -> List[str]:
    """Acronyms the job ad defines for its own product, e.g. 'Sectigo Certificate Manager (SCM)'."""
    return sorted({match.group(1).casefold() for match in _EMPLOYER_ACRONYM_PATTERN.finditer(job_description)})


def extract_job_criteria(job_description: str) -> Tuple[List[dict], List[dict]]:
    """
    Extract assessable candidate criteria and separately retain employer benefits.
    GLiNER provides entity hints; the complete source statement remains visible.
    """
    job_description = sanitize_text(job_description)
    requirements, excluded, seen = [], [], set()
    section = None
    for sentence in split_into_sentences(_isolate_job_headings(job_description)):
        normalized = re.sub(r"\s+", " ", sentence).strip().rstrip(" ;,")
        if JOB_SECTION_HEADING_PATTERN.fullmatch(normalized):
            section = _section_for_heading(normalized) or section
        key = normalized.casefold().strip(" .;:-")
        if not key or key in seen:
            continue
        seen.add(key)

        exclusion_reason = _job_exclusion_reason(normalized)
        if (
            not exclusion_reason
            and section == "employer"
            and not JOB_SECTION_HEADING_PATTERN.fullmatch(normalized)
        ):
            exclusion_reason = "Employer, company, benefits or role-narrative section; not a candidate requirement."
        if exclusion_reason:
            excluded.append({
                "statement": normalized,
                "category": "job posting context",
                "reason": exclusion_reason,
            })
            continue

        entities = _unique_entities(sentence)
        lowered = normalized.casefold()
        # Statements that state their own priority ("... skills required", "... preferred")
        # are criteria even when GLiNER finds no entity in them.
        explicit_priority = bool(
            REQUIRED_PATTERN.search(normalized) or PREFERRED_PATTERN.search(normalized)
        )
        listed_under_requirements = section == "required" and 2 <= len(normalized.split()) <= 40
        has_requirement_signal = bool(entities) or explicit_priority or listed_under_requirements or any(
            cue in lowered for cue in (
                "experience", "knowledge", "ability", "proficient",
                "familiar", "understanding", "communication", "troubleshoot",
                "responsible", "support", "degree", "certification", "english",
                "provide", "record", "log", "logging", "track", "tracking", "incident", "manage", "maintain", "assist", "monitor"
            )
        )
        if not has_requirement_signal:
            continue

        category = _category(normalized, entities)
        criterion_type = _criterion_type(normalized, category)
        priority, priority_source = _priority(normalized, criterion_type, section)
        requirements.append({
            "requirement": normalized,
            "category": category,
            "criterion_type": criterion_type,
            "priority": priority,
            "priority_source": priority_source,
            "entities": [{"text": entity["text"], "type": entity["type"]} for entity in entities],
            "source_text": sentence
        })
    # Preserve explicit minimum-experience criteria even when GLiNER fails to
    # return an entity for the duration phrase. This is a deterministic criterion
    # extraction rule, not a candidate-skill vocabulary.
    for match in _MINIMUM_YEARS_PATTERN.finditer(job_description):
        start = max(
            job_description.rfind(".", 0, match.start()),
            job_description.rfind(";", 0, match.start()),
            job_description.rfind("\n", 0, match.start()),
        ) + 1
        endings = [
            position for position in (
                job_description.find(".", match.end()),
                job_description.find(";", match.end()),
                job_description.find("\n", match.end()),
            )
            if position >= 0
        ]
        end = min(endings) if endings else len(job_description)
        statement = re.sub(r"\s+", " ", job_description[start:end]).strip(" .;:-")
        if not _is_professional_software_experience_requirement(statement):
            continue
        normalized_statement = statement.casefold()
        if any(
            normalized_statement in (item.get("requirement", "").casefold())
            or item.get("requirement", "").casefold() in normalized_statement
            for item in requirements
        ):
            continue
        category = "qualification"
        priority, priority_source = _priority(statement, "qualification")
        requirements.append({
            "requirement": statement,
            "category": category,
            "criterion_type": "qualification",
            "priority": priority,
            "priority_source": priority_source,
            "entities": [],
            "source_text": statement,
        })

    grouped = _group_job_requirements(requirements)
    employer_terms = _employer_specific_terms(job_description)
    for item in grouped:
        item["employer_terms"] = employer_terms
    return grouped, excluded


def extract_job_requirements(job_description: str) -> List[dict]:
    """Backward-compatible helper returning only assessable criteria."""
    requirements, _ = extract_job_criteria(job_description)
    return requirements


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

def _entity_overlap(requirement: dict, evidence: dict) -> float:
    """Return exact phrase overlap between GLiNER entity spans."""
    req_terms = {
        re.sub(r"\s+", " ", entity["text"].casefold()).strip(" .,:;")
        for entity in requirement.get("entities", [])
    }
    cv_terms = {
        re.sub(r"\s+", " ", entity["text"].casefold()).strip(" .,:;")
        for entity in evidence.get("entities", [])
    }
    req_terms.discard("")
    cv_terms.discard("")
    if not req_terms:
        return 0.0
    return len(req_terms & cv_terms) / len(req_terms)


def _semantic_entity_overlap(
    requirement: dict,
    evidence: dict,
    entity_embeddings=None,
    entity_indices=None
) -> float:
    """
    Estimate whether extracted entity phrases are semantically related.
    Entity vectors are precomputed once per evaluation to avoid repeated
    transformer calls for every requirement/evidence pair.
    """
    req_terms = [entity["text"].casefold() for entity in requirement.get("entities", []) if entity.get("text")]
    cv_terms = [entity["text"].casefold() for entity in evidence.get("entities", []) if entity.get("text")]
    if not req_terms or not cv_terms:
        return 0.0

    if entity_embeddings is None or entity_indices is None:
        return _entity_overlap(requirement, evidence)

    req_positions = [entity_indices[term] for term in req_terms if term in entity_indices]
    cv_positions = [entity_indices[term] for term in cv_terms if term in entity_indices]
    if not req_positions or not cv_positions:
        return _entity_overlap(requirement, evidence)

    similarities = util.cos_sim(
        entity_embeddings[req_positions],
        entity_embeddings[cv_positions]
    )
    best_per_requirement = similarities.max(dim=1).values
    return float(best_per_requirement.mean().item())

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



TECHNICAL_ENTITY_TYPES = {
    "technical skill", "software", "tool", "methodology", "language",
}

# These are generic category words, not named technologies. Excluding them
# prevents a sentence about "software development" from proving a specific
# support or engineering capability merely because it contains "software".
GENERIC_TECHNICAL_ENTITY_NAMES = {
    "software", "hardware", "technology", "technologies",
    "application", "applications", "system", "systems",
    "tool", "tools", "platform", "platforms",
    "software development", "hardware problems",
}


GENERIC_ENTITY_WORDS = frozenset({
    "design", "development", "developer", "testing", "documentation", "engineering",
    "implementation", "maintenance", "support", "management", "services", "service",
    "solutions", "code", "coding", "software", "hardware", "application", "applications",
})


def _normalize_technical_entity(value: str) -> str:
    """Normalize punctuation, versions, common plurals, and REST/RESTful variants."""
    value = re.sub(r"\s+v?\d+(?:[./]\d+)*$", "", _fold_diacritics(value).casefold().strip())
    tokens = re.findall(r"[a-z0-9]+(?:[+#]+)?", value)
    normalized = []
    for token in tokens:
        if token == "restful":
            token = "rest"
        elif token == "apis":
            token = "api"
        elif token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is", "os")):
            token = token[:-1]  # "pipelines" == "pipeline"; applied to both sides
        normalized.append(token)
    return "".join(normalized)


def _explicit_technical_entity_matches(requirement: dict, evidence: dict) -> Tuple[List[str], List[str]]:
    """
    Compare named technical entities from GLiNER against the original CV text.

    The vocabulary remains model-extracted rather than a hardcoded technology
    list. Generic category words such as "software" are not treated as named
    technologies; exact matching is reserved for standalone requirements.
    """
    required = []
    seen = set()
    generic = {_normalize_technical_entity(item) for item in GENERIC_TECHNICAL_ENTITY_NAMES}
    employer = {
        _normalize_technical_entity(term)
        for term in (requirement.get("employer_terms") or ())
        if term
    }
    for entity in requirement.get("entities", []):
        entity_type = (entity.get("type") or "").casefold()
        name = (entity.get("text") or "").strip()
        normalized = _normalize_technical_entity(name)
        # The employer's own product name (e.g. "SCM") cannot appear in any other
        # candidate's CV; requiring it would cap every candidate at Partial.
        if any(term and term in normalized for term in employer):
            continue
        # An entity made only of generic words or action verbs ("design", "develop",
        # "testing") names no technology. Matching it must not prove a criterion on its
        # own: "HW/SW design" would otherwise satisfy "Design ... backend services".
        name_tokens = re.findall(r"[a-z0-9]+", name.casefold())
        if name_tokens and all(
            _ACTION_CUE_PATTERN.search(token)
            or token in _EVIDENCE_MATCH_STOP_WORDS
            or token in GENERIC_ENTITY_WORDS
            for token in name_tokens
        ):
            continue
        # "X-based ..." spans ("Spring-based application development") name technology X;
        # the tail never appears next to it in a CV. The literal span is still tried first
        # (see below); X alone is only a fallback, and only for this pattern, because
        # stripping words from every entity turned "distributed services" into the very
        # common word "distributed".
        fallback = None
        if "based" in name_tokens and name_tokens.index("based") > 0:
            head = name_tokens[: name_tokens.index("based")]
            # "software-based coordination" must not reduce to "software", which is in every CV
            if not all(
                _ACTION_CUE_PATTERN.search(t) or t in _EVIDENCE_MATCH_STOP_WORDS or t in GENERIC_ENTITY_WORDS
                for t in head
            ):
                fallback = [_normalize_technical_entity(" ".join(head))]
        elif "/" in name and len(name_tokens) >= 2:
            # "TLS/SSL" is written "TLS, and SSL" in running text; "CI/CD pipelines" may be
            # singular. Every part must still be present.
            fallback = [_normalize_technical_entity(token) for token in name_tokens]
        if (
            entity_type in TECHNICAL_ENTITY_TYPES
            and normalized
            and normalized not in generic
            and normalized not in seen
        ):
            required.append((name, normalized, fallback))
            seen.add(normalized)

    if not required:
        return [], []

    quote = evidence.get("quote") or evidence.get("text") or ""
    source_tokens = re.findall(r"[a-z0-9]+(?:[+#]+)?", _fold_diacritics(quote).casefold())
    source_terms = set()
    for start in range(len(source_tokens)):
        for width in range(1, min(4, len(source_tokens) - start) + 1):
            source_terms.add(_normalize_technical_entity(" ".join(source_tokens[start:start + width])))

    # Single tokens, plus the head of a "...based" token: PDF line wraps often drop the
    # hyphen ("Linux-\nbased" -> "Linuxbased").
    single_terms = set()
    for token in source_tokens:
        single_terms.add(_normalize_technical_entity(token))
        if token.endswith("based") and len(token) > 5:
            single_terms.add(_normalize_technical_entity(token[:-5]))
    matched = [
        original
        for original, normalized, fallback in required
        if normalized in source_terms or (fallback and all(term in single_terms for term in fallback))
    ]
    # "Familiarity with A, B, C, or D": the job ad accepts any one of them. Named
    # items on both sides of "or" make the list any-of; "A and B" lists stay all-of.
    requirement_text = " ".join(
        [requirement.get("requirement", "")] + list(requirement.get("source_statements") or [])
    ).casefold()
    or_match = re.search(r"\bor\b", requirement_text)
    if or_match and matched and len(required) >= 2:
        positions = [requirement_text.find(item[0].casefold()) for item in required]
        after_or = requirement_text[or_match.end():]
        and_after_or = re.search(r"\band\b", after_or)
        and_pos = or_match.end() + and_after_or.start() if and_after_or else None
        # "Jira (or equivalent tool) and AutoCAD": an item after a later "and" is still required.
        required_after_and = and_pos is not None and any(pos > and_pos for pos in positions)
        if (
            any(0 <= pos < or_match.start() for pos in positions)
            and any(pos > or_match.start() for pos in positions)
            and not required_after_and
        ):
            return matched, list(matched)
    return matched, [original for original, _, _ in required]


_EVIDENCE_MATCH_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "to", "for", "with", "from",
    "that", "this", "is", "are", "be", "been", "being", "was", "were",
    "as", "at", "by", "on", "in", "into", "within", "while", "under",
    "over", "through", "using", "use", "experience", "experienced",
    "strong", "skill", "skills", "ability", "able", "understanding",
    "knowledge", "familiar", "familiarity", "proficiency", "proficient",
    "modern", "practical", "role", "candidate", "requirement", "requirements",
    "closely", "effectively", "high", "quality", "solution", "solutions",
    "environment", "environments", "working", "work",
    # Generic head nouns ("source control systems", "testing practices"): the
    # distinguishing words carry the meaning, the head noun is often omitted in CVs.
    "system", "systems", "tool", "tools", "practice", "practices",
    "principle", "principles", "technology", "technologies",
    "platform", "platforms", "functionality", "ecosystem",
})

# A stated level such as "fluent" or "C1" is read as covering both spoken and written use.
FLUENT_IMPLIES_BOTH_MODES = True
# Short phrases (e.g. a list item such as "certificate authorities") cannot reach a whole-
# sentence cosine similarity of 0.72 against a long CV bullet, so for them an exact
# lexical coverage is used instead. Calibrate on the labelled set.
SHORT_PHRASE_MAX_TOKENS = 6


def _stem_once(token: str) -> str:
    """Apply light morphology for comparing ordinary words, not skill aliases."""
    token = token.casefold()
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        token = token[:-3]
        if len(token) > 2 and token[-1] == token[-2]:
            token = token[:-1]
        return token
    if token.endswith("ed") and len(token) > 4:
        token = token[:-2]
        if len(token) > 2 and token[-1] == token[-2]:
            token = token[:-1]
        return token
    if token.endswith("ive") and len(token) > 6:
        return token[:-3] + "at"
    if token.endswith("s") and len(token) > 4:
        return token[:-1]
    if token.endswith("e") and len(token) > 5:
        return token[:-1]
    return token


def _normalize_evidence_match_token(token: str) -> str:
    """Stem to a fixed point so singular/plural/-e variants compare equal."""
    token = token.casefold()
    for _ in range(3):
        stemmed = _stem_once(token)
        if stemmed == token:
            break
        token = stemmed
    return token


def _evidence_content_tokens(text: str) -> set:
    tokens = re.findall(r"[a-z0-9]+", _fold_diacritics(text).casefold())
    return {
        normalized
        for token in tokens
        if token not in _EVIDENCE_MATCH_STOP_WORDS
        for normalized in [_normalize_evidence_match_token(token)]
        if len(normalized) > 1
    }


def _lexical_reference_text(requirement: dict) -> str:
    """Single-statement groups are scored against their original sentence.

    A group label such as "Troubleshooting and incident management" replaces the
    sentence it was built from; word coverage against the label made a near-verbatim
    CV bullet score 0.33. Multi-statement groups keep the label.
    """
    statements = [t for t in (requirement.get("source_statements") or []) if t and t.strip()]
    if len(statements) == 1:
        return statements[0]
    return requirement.get("requirement", "")


def _requirement_evidence_coverage(
    requirement_text: str, evidence_text: str, ignore_terms=()
) -> float:
    """Measure content-word coverage; semantic similarity alone never suffices."""
    required = _evidence_content_tokens(requirement_text)
    ignored = {_normalize_evidence_match_token(term) for term in (ignore_terms or ())}
    required = required - ignored
    available = _evidence_content_tokens(evidence_text)
    if not required:
        return 0.0

    # SaaS is a deployment model, not a synonym for an enterprise application.
    # Do not infer it from generic references to enterprise platforms.
    if "saas" in required and "saas" not in available:
        return 0.0

    return len(required & available) / len(required)


def _assess_evidence(
    requirement: dict,
    evidence: dict,
    similarity: float,
    entity_embeddings=None,
    entity_indices=None,
) -> Tuple[str, str, float]:
    """Assess evidence with direct/contextual rules before generic semantic similarity."""
    evidence_type = evidence.get("evidence_type", "context")
    if evidence_type == "heading_or_title":
        return "Missing", "title_only_not_evidence", 0.0

    requirement_text = requirement.get("requirement", "")
    if evidence_type == "calculated_experience_duration":
        minimum_years = _minimum_experience_years(requirement_text)
        if minimum_years is not None and _is_professional_software_experience_requirement(requirement_text):
            required_months = minimum_years * 12
            documented_months = float(evidence.get("experience_months", 0) or 0)
            if documented_months <= 0:
                return (
                    "Missing",
                    "no_dated_professional_software_roles_found",
                    0.0,
                )
            if documented_months >= required_months:
                return (
                    "Full Match",
                    "computed_professional_software_experience_meets_minimum",
                    80.0,
                )
            # Below-threshold experience is Partial at most 50 points; the
            # partial credit scales with the fraction of the stated duration.
            proportional_points = (
                round(50.0 * documented_months / required_months, 2)
                if required_months else 0.0
            )
            return (
                "Partial Match",
                "computed_professional_software_experience_below_minimum",
                min(proportional_points, 50.0),
            )

    support_level = _evidence_support_level(requirement_text, evidence)
    if (
        support_level == "direct"
        and re.search(r"\b(?:bachelor'?s|baccalaureate)\s+degree\b", requirement_text, re.IGNORECASE)
    ):
        # A completed degree is a factual credential; it does not need to be
        # expressed as an action statement to qualify as direct evidence.
        return "Full Match", "direct_source_grounded_task_evidence", 80.0

    if (
        support_level == "inferred"
        and re.search(r"\b(?:bachelor'?s|baccalaureate)\s+degree\b", requirement_text, re.IGNORECASE)
    ):
        # The CV identifies a relevant university faculty/programme and a
        # completed date range, but does not state the award title explicitly.
        return "Full Match", "inferred_bachelor_from_completed_relevant_university_study", 80.0

    if support_level == "contextual":
        # Customer-facing roles, software debugging, and English CV text are
        # useful transferable context, not proof of the exact job criterion.
        return "Partial Match", "contextual_transferable_evidence", 50.0

    # A REST API action is direct only when every other named technology in the
    # same requirement is also present. This prevents a REST-only passage from
    # satisfying a broader Java/Spring + REST requirement.
    requirement_text_for_api = requirement.get("requirement", "")
    quote_text_for_api = evidence.get("quote") or evidence.get("text") or ""
    if re.search(r"\brest(?:ful)?\s+apis?\b", requirement_text_for_api, re.IGNORECASE):
        api_present = bool(re.search(r"\brest(?:ful)?\s+apis?\b", quote_text_for_api, re.IGNORECASE))
        api_action = bool(re.search(
            r"\b(build|built|building|develop|developed|developing|implement|implemented|"
            r"implementing|create|created|creating|consume|consumed|consuming|maintain|maintained)\b",
            quote_text_for_api,
            re.IGNORECASE,
        ))
        if api_present and api_action:
            api_matched, api_required = _explicit_technical_entity_matches(requirement, evidence)
            all_named_technologies_present = (
                not api_required or len(api_matched) == len(api_required)
            )
            if all_named_technologies_present and evidence_type == "action_statement":
                if api_required:
                    return "Full Match", "explicit_named_technical_skills_in_action_evidence", 80.0
                return "Full Match", "direct_source_grounded_task_evidence", 80.0
            if api_present and evidence_type in (
                "skills_list", "experience_context", "context_window", "context"
            ):
                return "Partial Match", "explicit_but_limited_or_context_only_evidence", 50.0

    if support_level == "direct":
        quote = (evidence.get("quote") or evidence.get("text") or "").casefold()
        requirement_text = requirement.get("requirement", "").casefold()
        # Grouped labels (e.g. "Language proficiency") can hide qualifiers
        # from the original job post (e.g. "spoken and written"). Preserve and
        # inspect those source statements when applying criterion-specific rules.
        original_requirement_text = " ".join(
            [requirement_text]
            + list(requirement.get("source_statements", []))
            + [
                f"{item.get('requirement', '')} {item.get('source_text', '')}"
                for item in requirement.get("source_details", [])
            ]
        ).casefold()

        if "english" in original_requirement_text or "language proficiency" in requirement_text:
            speaks = bool(re.search(r"\b(spoken|speaking|verbal|oral)\b", quote))
            writes = bool(re.search(r"\b(written|writing)\b", quote))
            asks_both = (
                re.search(r"\b(spoken|verbal|oral)\b", original_requirement_text)
                and re.search(r"\b(written|writing)\b", original_requirement_text)
            )
            general_level = FLUENT_IMPLIES_BOTH_MODES and bool(re.search(
                r"\b(native|fluent|bilingual|proficient|advanced|c1|c2)\b", quote
            ))
            if asks_both and general_level and not (speaks and writes):
                return "Full Match", "explicit_general_english_level_covers_both_modes", 80.0
            if asks_both and not (speaks and writes):
                return "Partial Match", "explicit_english_level_but_modes_not_both_proven", 60.0
            if asks_both and speaks and writes:
                return "Full Match", "explicit_spoken_and_written_english_evidence", 80.0

        if evidence_type in ("skills_list", "experience_context", "context_window"):
            return "Partial Match", "explicit_but_limited_or_context_only_evidence", 50.0
        return "Full Match", "direct_source_grounded_task_evidence", 80.0

    if requirement.get("criterion_type") == "responsibility" and evidence_type == "skills_list":
        return "Missing", "skills_list_does_not_demonstrate_responsibility", 0.0

    # Exact named-technology matching is for individual requirements only.
    # Grouped capabilities (notably ID 11's troubleshooting/incident criterion)
    # combine different duties and tool references; treating every extracted
    # entity in that group as a required technology creates false evidence.
    group_key = requirement.get("group_key")
    is_standalone_requirement = not group_key or group_key.startswith("standalone:")
    if is_standalone_requirement:
        matched_technical, required_technical = _explicit_technical_entity_matches(
            requirement, evidence
        )
    else:
        matched_technical, required_technical = [], []

    if required_technical:
        if not matched_technical:
            requirement_text = requirement.get("requirement", "").casefold()
            quote_text = (evidence.get("quote") or evidence.get("text") or "").casefold()
            if "saas" not in requirement_text or re.search(r"\bsaas\b", quote_text):
                semantic_technical_overlap = _semantic_entity_overlap(
                    requirement, evidence, entity_embeddings, entity_indices
                )
                if (
                    semantic_technical_overlap >= 0.72
                    and similarity >= 0.48
                    and evidence_type in (
                        "action_statement", "experience_context", "context_window", "skills_list"
                    )
                ):
                    return (
                        "Partial Match",
                        "semantically_related_technical_entities",
                        50.0,
                    )
            return "Missing", "no_exact_named_technical_entity_evidence", 0.0
        coverage = len(matched_technical) / len(required_technical)
        if evidence_type == "skills_list":
            return "Partial Match", "named_skill_list_without_proficiency_depth", 50.0
        if evidence_type in ("experience_context", "context_window"):
            return "Partial Match", "named_technical_skill_in_experience_context", 50.0
        if evidence_type == "action_statement" and coverage >= 1.0:
            return "Full Match", "explicit_named_technical_skills_in_action_evidence", 80.0
        return "Partial Match", "partial_named_technical_skill_overlap", 50.0

    if not required_technical:
        quote_text = evidence.get("quote") or evidence.get("text") or ""
        reference_text = _lexical_reference_text(requirement)
        employer_terms = requirement.get("employer_terms") or ()
        lexical_coverage = _requirement_evidence_coverage(
            reference_text, quote_text, employer_terms
        )
        reference_tokens = _evidence_content_tokens(reference_text) - {
            _normalize_evidence_match_token(term) for term in employer_terms
        }
        short_phrase = 0 < len(reference_tokens) <= SHORT_PHRASE_MAX_TOKENS
        if (
            evidence_type == "action_statement"
            and lexical_coverage >= 0.80
            and (similarity >= 0.72 or (short_phrase and lexical_coverage >= 0.99))
        ):
            return "Full Match", "lexical_overlap_in_action_evidence", 80.0
        if similarity >= 0.60 and lexical_coverage >= 0.40:
            return "Partial Match", "lexical_overlap_in_source_context", 50.0

    # Generic entity alignment is used only for criteria without a specialized
    # evidence rule. Similarity retrieves passages; it does not establish a match.
    exact_overlap = _entity_overlap(requirement, evidence)
    semantic_overlap = _semantic_entity_overlap(
        requirement, evidence, entity_embeddings, entity_indices
    )
    entity_support = max(exact_overlap, semantic_overlap)
    if (
        entity_support >= 0.68
        and similarity >= 0.42
        and evidence_type in ("action_statement", "skills_list")
    ):
        if evidence_type == "skills_list":
            return "Partial Match", "named_skill_list_without_proficiency_depth", 50.0
        return "Partial Match", "semantically_aligned_action_evidence", 50.0

    return "Missing", "retrieved_passage_lacks_sufficient_support", 0.0


def _split_requirement_components(requirement_text: str) -> List[str]:
    """Split only compact, list-like criteria into independently assessable parts.

    Long responsibilities and full prose sentences are deliberately left intact.
    Component scoring is reserved for short enumerations of separate capabilities
    or named technologies; it must not turn every clause in a job-ad sentence into
    a new requirement.
    """
    original = (requirement_text or "").strip()
    text = re.sub(r"\s+", " ", original).strip(" .;:")
    lowered = text.casefold()

    # "... integrations with enterprise systems, certificate authorities, ..." lists
    # separate integration targets. Score each so partial coverage earns proportional
    # points instead of one flat Partial.
    tail = re.search(r"\bintegrations?\s+with\s+(.+)$", text, re.IGNORECASE)
    if tail and re.search(r",|\band\b", tail.group(1)):
        items = [
            item.strip(" .;:-")
            for item in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", tail.group(1))
        ]
        items = [item for item in items if item]
        if 2 <= len(items) <= 5 and all(len(item.split()) <= 5 for item in items):
            return items

    if (
        not text
        or len(text) > 140
        or len(text.split()) > 18
        or re.search(r"\b(?:degree|bachelor|language proficiency|english)\b", lowered)
        or _minimum_experience_years(text) is not None
        or re.match(r"^(?:ability|willingness|capacity|focus)\b", lowered)
    ):
        return []

    text = re.sub(
        r"^(?:(?:minimum|at least|strong|solid|proven|demonstrated)\s+)*"
        r"(?:(?:professional\s+)?experience\s+(?:working\s+with|building|consuming|"
        r"with|in|using|of)\s+|"
        r"(?:knowledge|understanding|familiarity)\s+(?:of|with|in)\s+)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    parts = re.split(r"\s*[,;]\s*|\s+(?:and|or|as well as)\s+", text, flags=re.IGNORECASE)
    cleaned = []
    for part in parts:
        part = re.sub(r"^(?:and|or|both|either)\s+", "", part, flags=re.IGNORECASE)
        part = re.sub(
            r"^(?:(?:professional\s+)?experience\s+(?:working\s+with|with|in|using|of)\s+)",
            "",
            part,
            flags=re.IGNORECASE,
        )
        part = part.strip(" .;:-")
        if not part:
            continue
        tokens = part.split()
        if len(tokens) > 7:
            return []
        # Reject verb-led/action clauses. Such text describes one responsibility,
        # not a list of independent requirements.
        if (
            _ACTION_CUE_PATTERN.search(part)
            or _COMPONENT_ACTION_GERUND_PATTERN.match(part)
        ):
            return []
        if re.fullmatch(r"(?:a|an|the|of|with|for|to|and|or|other)", part, re.IGNORECASE):
            continue
        cleaned.append(part)

    if 2 <= len(cleaned) <= 5:
        return cleaned
    return []

def _combine_component_assessments(components: List[dict]):
    """Combine component statuses without allowing one supported part to satisfy all."""
    if not components:
        return None
    total_points = sum(float(item.get("score", 0) or 0) for item in components)
    count = len(components)
    if all(item.get("status") == "Full Match" for item in components):
        return "Full Match", "all_requirement_components_supported", 80.0
    if any(item.get("status") in ("Full Match", "Partial Match") for item in components):
        # Preserve evidence granularity: two of three fully supported components
        # score more than one of three, while the result remains Partial Match.
        return "Partial Match", "component_coverage_partial", round(total_points / count, 2)
    return "Missing", "no_requirement_components_supported", 0.0


def _assess_requirement_components(
    requirement: dict,
    evidence: List[dict],
    evidence_embeddings,
    entity_embeddings=None,
    entity_indices=None,
):
    """Assess compound/grouped requirements one component at a time."""
    group_key = requirement.get("group_key")
    if group_key and not group_key.startswith("standalone:"):
        component_texts = []
    else:
        component_texts = _split_requirement_components(requirement.get("requirement", ""))

    if len(component_texts) < 2:
        return None

    candidate_indices = [
        index for index, item in enumerate(evidence)
        if item.get("evidence_type") != "heading_or_title"
    ]
    if not candidate_indices:
        return None

    component_embeddings = embedding_model.encode(
        component_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    similarity_matrix = util.cos_sim(component_embeddings, evidence_embeddings)
    component_results = []

    for component_index, component_text in enumerate(component_texts):
        component_requirement = dict(requirement)
        component_requirement["requirement"] = component_text
        component_requirement["source_statements"] = [component_text]
        component_requirement["source_details"] = []
        component_requirement["group_key"] = "standalone:component"
        component_tokens = set(re.findall(r"[a-z0-9]+", component_text.casefold()))
        component_requirement["entities"] = []
        for entity in requirement.get("entities", []):
            entity_tokens = set(
                re.findall(r"[a-z0-9]+", (entity.get("text") or "").casefold())
            )
            if not entity_tokens:
                continue
            overlap = len(entity_tokens & component_tokens) / len(entity_tokens)
            # Retain exact entities and allow a component phrase such as
            # "Spring-based development" to carry the "Spring Boot" entity.
            if entity_tokens.issubset(component_tokens) or (
                len(entity_tokens) > 1 and overlap >= 0.5
            ):
                component_requirement["entities"].append(entity)

        best = {
            "status": "Missing",
            "reason": "no_component_evidence",
            "score": 0.0,
            "similarity": 0.0,
            "cv_evidence": "",
            "evidence_type": "",
        }
        for evidence_index in candidate_indices:
            evidence_item = evidence[evidence_index]
            if evidence_item.get("evidence_type") == "calculated_experience_duration":
                continue
            similarity = float(similarity_matrix[component_index][evidence_index].item())
            status, reason, points = _assess_evidence(
                component_requirement,
                evidence_item,
                similarity,
                entity_embeddings,
                entity_indices,
            )

            # Semantic retrieval may identify a clearly relevant action passage
            # even when the CV uses a product name instead of the job-post phrase.
            # It can contribute Partial Match, but cannot create a Full Match
            # without stronger lexical or named-entity support.
            if status == "Missing" and not component_requirement.get("entities"):
                quote = evidence_item.get("quote") or evidence_item.get("text") or ""
                lexical_coverage = _requirement_evidence_coverage(component_text, quote)
                if (
                    evidence_item.get("evidence_type") == "action_statement"
                    and similarity >= 0.66
                    and lexical_coverage >= 0.20
                ):
                    status, reason, points = (
                        "Partial Match",
                        "semantically_retrieved_component_action_evidence",
                        50.0,
                    )

            rank = {"Full Match": 2, "Partial Match": 1, "Missing": 0}
            if (
                rank[status] > rank[best["status"]]
                or (
                    rank[status] == rank[best["status"]]
                    and similarity > best["similarity"]
                )
            ):
                best = {
                    "status": status,
                    "reason": reason,
                    "score": points,
                    "similarity": similarity,
                    "cv_evidence": evidence_item.get("quote") or evidence_item.get("text") or "",
                    "evidence_type": evidence_item.get("evidence_type", "context"),
                }

        component_results.append({
            "component": component_text,
            **best,
        })

    combined = _combine_component_assessments(component_results)
    if combined is None:
        return None
    supported = [item for item in component_results if item["status"] != "Missing"]
    combined_quote = "\n\n".join(
        f"[{item['component']}] {item['cv_evidence']}"
        for item in supported
        if item.get("cv_evidence")
    )
    confidence = max((item["similarity"] for item in supported), default=0.0)
    return {
        "status": combined[0],
        "reason": combined[1],
        "score": combined[2],
        "components": component_results,
        "component_count": len(component_results),
        "component_coverage_count": len(supported),
        "cv_evidence": combined_quote,
        "confidence": confidence,
    }


def _calculate_weighted_match_score(requirement_details: List[dict]) -> float:
    """Use the same priority weights as the Ollama prototype."""
    weighted_total = 0.0
    total_weight = 0.0
    for item in requirement_details:
        priority = item.get("priority", "unspecified")
        weight = PRIORITY_WEIGHTS.get(priority, PRIORITY_WEIGHTS["unspecified"])
        weighted_total += float(item.get("score", 0) or 0) * weight
        total_weight += weight
    return round(weighted_total / total_weight, 2) if total_weight else 0.0


def _aggregate_relevant_evidence(
    evidence: List[dict],
    similarities: List[float],
    min_similarity: float = 0.30,
    max_passages: int = 4,
):
    """Combine relevant CV excerpts as partial-only supporting context."""
    ranked = sorted(
        (
            (index, float(score))
            for index, score in enumerate(similarities)
            if score >= min_similarity
            and evidence[index].get("evidence_type") not in (
                "heading_or_title",
                "calculated_experience_duration",
            )
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    selected = []
    seen = set()
    for index, score in ranked:
        item = evidence[index]
        quote = item.get("quote") or item.get("text") or ""
        normalized = re.sub(r"\s+", " ", quote.casefold()).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        selected.append((item, score))
        if len(selected) >= max_passages:
            break

    if len(selected) < 2:
        return None, 0.0

    combined_text = "\n[Separate CV excerpt]\n".join(
        item.get("quote") or item.get("text") or ""
        for item, _ in selected
    )
    combined_entities = []
    seen_entities = set()
    for item, _ in selected:
        for entity in item.get("entities", []):
            key = ((entity.get("text") or "").casefold(), (entity.get("type") or "").casefold())
            if key[0] and key not in seen_entities:
                seen_entities.add(key)
                combined_entities.append(entity)

    return ({
        "label": "Combined relevant CV excerpts",
        "quote": combined_text,
        "text": combined_text,
        "evidence_type": "context_window",
        "entities": combined_entities,
        "combined_passages": len(selected),
    }, max(score for _, score in selected))


def _assessment_requirement(req: dict) -> dict:
    """Requirement text used by the evidence rules.

    A group built from ONE statement is assessed with that statement, not its short
    label. The label drops qualifiers that select the right rule: "Troubleshooting and
    incident management" lost "production environments", so a software engineer's
    production troubleshooting was judged by the IT help-desk rule and capped at Partial.
    Groups of several statements keep the label (their members describe different duties).
    """
    assessed = dict(req)
    statements = [t for t in (req.get("source_statements") or []) if t and t.strip()]
    assessed["requirement"] = statements[0] if len(statements) == 1 else req.get("requirement", "")
    return assessed


def calculate_hybrid_match_score(job_description: str, cv_text: str) -> dict:
    """Group related job duties, retrieve CV evidence, and score with Ollama-compatible weights."""
    job_description = sanitize_text(job_description)
    cv_text = sanitize_text(cv_text)
    if not cv_text or not cv_text.strip():
        return {
            "score": 0.0,
            "match_results": [],
            "requirements": [],
            "excluded_job_information": [],
            "cv_evidence": [],
            "explanation": "Empty CV text.",
        }

    requirements, excluded = extract_job_criteria(job_description)
    evidence = extract_cv_evidence(cv_text)
    calculated_experience = _build_professional_experience_evidence(cv_text)
    if calculated_experience is not None:
        evidence.append(calculated_experience)
    if not requirements:
        return {
            "score": 0.0,
            "match_results": [],
            "requirements": [],
            "excluded_job_information": excluded,
            "cv_evidence": evidence,
            "explanation": "No assessable job criteria could be extracted.",
        }
    if not evidence:
        return {
            "score": 0.0,
            "match_results": [],
            "requirements": requirements,
            "excluded_job_information": excluded,
            "cv_evidence": [],
            "explanation": "No usable CV text was extracted.",
        }

    evidence_texts = [item["text"] for item in evidence]
    evidence_embeddings = embedding_model.encode(
        evidence_texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    entity_terms = list(dict.fromkeys(
        entity["text"].casefold()
        for record in requirements + evidence
        for entity in record.get("entities", [])
        if entity.get("text")
    ))
    entity_indices = {term: index for index, term in enumerate(entity_terms)}
    entity_embeddings = (
        embedding_model.encode(
            entity_terms,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if entity_terms else None
    )

    requirement_details = []
    required_total = 0.0
    required_count = 0
    fully_matched = partial = missing = required_without_evidence = 0
    evidence_covered = 0

    for req in requirements:
        source_details = req.get("source_details") or [{
            "requirement": req["requirement"],
            "source_text": req.get("source_text", req["requirement"]),
            "category": req.get("category", "job criterion"),
            "criterion_type": req.get("criterion_type", "job criterion"),
            "priority": req.get("priority", "unspecified"),
            "entities": req.get("entities", []),
        }]
        source_texts = [
            item.get("requirement") or item.get("source_text") or req["requirement"]
            for item in source_details
        ]
        source_embeddings = embedding_model.encode(
            source_texts,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        similarity_matrix = util.cos_sim(source_embeddings, evidence_embeddings)
        best_similarity_per_evidence = similarity_matrix.max(dim=0).values
        # Evidence rules must inspect the canonical grouped capability, not a
        # concatenation of every original sentence. Mixing unrelated phrases
        # (e.g. "video conference" in an incident-logging sentence) can cause
        # an earlier keyword rule to mask the actual capability being assessed.
        grouped_assessment_requirement = _assessment_requirement(req)

        is_duration_requirement = _is_professional_software_experience_requirement(
            req.get("requirement", "")
        )
        candidate_indices = [
            index for index, item in enumerate(evidence)
            if item.get("evidence_type") != "heading_or_title"
            and item.get("evidence_type") != "calculated_experience_duration"
        ]
        if is_duration_requirement:
            calculated_indices = [
                index for index, item in enumerate(evidence)
                if item.get("evidence_type") == "calculated_experience_duration"
            ]
            if calculated_indices:
                candidate_indices = calculated_indices
        component_assessment = None
        if not candidate_indices:
            status, strength, points = "Missing", "no_substantive_cv_passage", 0.0
            best_idx = None
            best_similarity = 0.0
            best_evidence = None
            closest_evidence = None
            ranked = []
        else:
            assessed = {}
            for candidate_idx in candidate_indices:
                candidate_similarity = float(best_similarity_per_evidence[candidate_idx].item())
                assessed[candidate_idx] = _assess_evidence(
                    grouped_assessment_requirement,
                    evidence[candidate_idx],
                    candidate_similarity,
                    entity_embeddings,
                    entity_indices,
                )

            status_rank = {"Full Match": 2, "Partial Match": 1, "Missing": 0}
            ranked = sorted(
                candidate_indices,
                key=lambda index: (
                    status_rank[assessed[index][0]],
                    float(best_similarity_per_evidence[index].item()),
                ),
                reverse=True,
            )
            best_idx = ranked[0]
            best_similarity = float(best_similarity_per_evidence[best_idx].item())
            best_evidence = evidence[best_idx]
            status, strength, points = assessed[best_idx]

            combined_evidence, combined_similarity = _aggregate_relevant_evidence(
                evidence,
                [float(value.item()) for value in best_similarity_per_evidence],
            )
            if combined_evidence is not None and status != "Full Match":
                combined_status, combined_reason, combined_points = _assess_evidence(
                    grouped_assessment_requirement,
                    combined_evidence,
                    combined_similarity,
                    entity_embeddings,
                    entity_indices,
                )
                if combined_status != "Missing":
                    status = "Partial Match"
                    strength = "combined_passages_partial_only"
                    points = 50.0
                    best_evidence = combined_evidence
                    best_similarity = combined_similarity

            component_assessment = _assess_requirement_components(
                grouped_assessment_requirement,
                evidence,
                evidence_embeddings,
                entity_embeddings,
                entity_indices,
            )
            if component_assessment is not None:
                status = component_assessment["status"]
                strength = component_assessment["reason"]
                points = component_assessment["score"]
                best_similarity = component_assessment["confidence"]
                if component_assessment["cv_evidence"]:
                    best_evidence = {
                        "text": component_assessment["cv_evidence"],
                        "quote": component_assessment["cv_evidence"],
                        "evidence_type": "component_evidence_summary",
                    }

            closest_idx = max(
                candidate_indices,
                key=lambda index: float(best_similarity_per_evidence[index].item()),
            )
            closest_evidence = evidence[closest_idx]

        if req.get("priority") == "required":
            required_total += points
            required_count += 1
            if status == "Missing":
                required_without_evidence += 1

        if status == "Full Match":
            fully_matched += 1
        elif status == "Partial Match":
            partial += 1
        else:
            missing += 1

        if status in ("Full Match", "Partial Match"):
            evidence_covered += 1

        alternatives = []
        for index in ranked[1:4]:
            alternatives.append({
                "text": evidence[index]["text"],
                "evidence_type": evidence[index].get("evidence_type", "context"),
                "similarity": round(float(best_similarity_per_evidence[index].item()), 3),
            })

        if strength == "computed_professional_software_experience_below_minimum":
            note = (
                "Professional software-development months were calculated from dated software-role entries "
                "in the CV. The documented duration is below the job's stated minimum; partial points are "
                "scaled to the documented share of the required duration."
            )
        elif strength == "computed_professional_software_experience_meets_minimum":
            note = (
                "Professional software-development months were calculated from dated software-role entries "
                "in the CV and meet the job's stated minimum."
            )
        elif strength == "no_dated_professional_software_roles_found":
            note = (
                "No qualifying dated software-development employment entries were identified in the CV. "
                "Internships, projects, sales, customer service, and IT support roles are not treated as "
                "regular professional software-development employment by this calculation."
            )
        elif strength == "inferred_bachelor_from_completed_relevant_university_study":
            note = (
                "The CV lists a completed university programme in a relevant engineering discipline "
                "with a dated study period of at least three academic years. The CV does not explicitly "
                "name the award as a bachelor's degree, so the education level is inferred from the "
                "programme and dates and should be verified against the formal diploma."
            )
        elif status == "Full Match":
            note = "Direct, source-grounded evidence supports this criterion. Review the excerpt to confirm its scope."
        elif strength == "contextual_transferable_evidence":
            note = (
                "This is transferable context, not direct proof of the exact job task. "
                "For example, customer-facing work supports communication, while an English CV supports written English only."
            )
        elif strength == "explicit_english_level_but_modes_not_both_proven":
            note = "The CV states an English level, but does not separately establish both spoken and written proficiency."
        elif strength == "combined_passages_partial_only":
            note = (
                "Relevant evidence appears across separate CV excerpts. These passages are combined "
                "for review but capped at Partial Match because they may refer to different roles or projects."
            )
        elif strength == "component_coverage_partial":
            note = (
                f"{component_assessment['component_coverage_count']} of "
                f"{component_assessment['component_count']} components have supporting evidence. "
                "The criterion receives proportional points rather than treating every Partial Match equally."
            )
        elif strength == "all_requirement_components_supported":
            note = "Every independently assessed component has direct supporting evidence."
        elif status == "Partial Match":
            note = "The CV supports part of this criterion, but does not establish the full requested depth or responsibility."
        else:
            note = "No sufficiently relevant source-grounded evidence was found. This does not prove the candidate lacks the skill."

        closest_payload = None
        if closest_evidence is not None:
            closest_idx = max(
                candidate_indices,
                key=lambda index: float(best_similarity_per_evidence[index].item()),
            )
            closest_payload = {
                "text": closest_evidence["text"],
                "evidence_type": closest_evidence.get("evidence_type", "context"),
                "similarity": round(float(best_similarity_per_evidence[closest_idx].item()), 3),
            }

        requirement_details.append({
            "requirement": req["requirement"],
            "source_statements": req.get("source_statements", [req["source_text"]]),
            "category": req.get("category", "job criterion"),
            "criterion_type": req.get("criterion_type", "job criterion"),
            "priority": req.get("priority", "unspecified"),
            "priority_source": req.get("priority_source", "not stated"),
            "status": status,
            "score": points,
            "confidence": round(best_similarity * 100, 1),
            "evidence_strength": strength,
            "cv_evidence": best_evidence["text"] if best_evidence is not None and status != "Missing" else "",
            "closest_evidence": closest_payload,
            "evidence_note": note,
            "alternative_evidence": alternatives,
            "component_evidence": (
                component_assessment["components"]
                if component_assessment is not None else []
            ),
            "component_coverage_count": (
                component_assessment["component_coverage_count"]
                if component_assessment is not None else None
            ),
            "component_count": (
                component_assessment["component_count"]
                if component_assessment is not None else None
            ),
        })

    # Preserve the Ollama-compatible 0–80 weighted points for comparison,
    # but also expose a conventional 0–100 percentage. A Full Match is 80
    # points, so displaying the raw value with a '%' sign understates the
    # normalized compatibility and makes a perfect result look like 80%.
    score = _calculate_weighted_match_score(requirement_details)
    compatibility_percent = round(score / 80.0 * 100.0, 2)
    required_score = round(required_total / required_count, 2) if required_count else None
    required_only_percent = (
        round(required_score / 80.0 * 100.0, 2)
        if required_score is not None else None
    )
    coverage = round(evidence_covered / len(requirements) * 100, 2)
    source_statement_count = sum(len(item.get("source_statements", [])) for item in requirements)

    explanation = (
        f"Evaluated {len(requirements)} grouped job criteria from {source_statement_count} source statements: "
        f"{fully_matched} fully matched, {partial} partially matched, and {missing} without sufficient evidence. "
        "Related duties are grouped to avoid counting several descriptions of the same capability as separate requirements. "
        "Partial matches can include transferable evidence, which must be reviewed by a human."
    )
    return {
        # "score" remains the historical Ollama-compatible point value (0–80).
        "score": score,
        "ollama_compatible_score": score,
        "score_scale_max": 80.0,
        "compatibility_percent": compatibility_percent,
        "evidence_coverage": coverage,
        "evidence_covered_count": evidence_covered,
        "requirements_count": len(requirements),
        "source_statement_count": source_statement_count,
        "excluded_information_count": len(excluded),
        "fully_matched": fully_matched,
        "partial_matches": partial,
        "missing": missing,
        "required_without_evidence": required_without_evidence,
        "required_only_score": required_score,
        "required_only_percent": required_only_percent,
        "required_count": required_count,
        "match_results": requirement_details,
        "requirements": requirements,
        "excluded_job_information": excluded,
        "cv_evidence": evidence,
        "explanation": explanation,
    }

def evaluate_bias(cv_text: str) -> dict:
    """Run a narrow lexical indicator scan, not a fairness or bias measurement."""
    text_lower = cv_text.lower()
    has_photo = bool(re.search(r"\b(photo|picture|fotografie|poza)\b", text_lower))
    has_marital = bool(re.search(r"\b(married|single|children|family|casatorit|necasatorit|copii)\b", text_lower))
    warnings = []
    if has_photo:
        warnings.append("CV contains photo references (potential visual-bias exposure).")
    if has_marital:
        warnings.append("CV contains marital-status or family details.")
    return {
        # A clean lexical scan must not be presented as a low-bias outcome.
        "bias_level": "Not assessed" if not warnings else "Review needed",
        "indicator_status": (
            "No configured text indicators detected" if not warnings
            else "Potential text indicators detected"
        ),
        "fairness_assessed": False,
        "risk_score_factors": len(warnings),
        "warnings": warnings,
        "recommendation": (
            "No configured text indicators were detected. This is not a fairness or disparate-impact result."
            if not warnings else
            "Review the flagged personal information and minimize unnecessary data. This scan does not establish disparate impact."
        )
    }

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