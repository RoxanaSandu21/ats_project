import re
from typing import Dict, List, Tuple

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

