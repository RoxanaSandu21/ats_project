import re
from typing import List, Tuple
from sentence_transformers import util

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

# A stated level such as "fluent" or "C1" does not independently prove both spoken and written proficiency.
FLUENT_IMPLIES_BOTH_MODES = False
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

