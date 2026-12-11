import re
from typing import List, Tuple
from . import entity_extraction as _entity_extraction

globals().update({k: v for k, v in vars(_entity_extraction).items() if not k.startswith("__")})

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



def _normalize_technical_entity(value: str) -> str:
    """Normalize punctuation, versions, common plurals, and REST/RESTful variants."""
    value = re.sub(r"\s+v?\d+(?:[./]\d+)*$", "", value.casefold().strip())
    tokens = re.findall(r"[a-z0-9]+(?:[+#]+)?", value)
    normalized = []
    for token in tokens:
        if token == "restful":
            token = "rest"
        elif token == "apis":
            token = "api"
        elif token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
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
    for entity in requirement.get("entities", []):
        entity_type = (entity.get("type") or "").casefold()
        name = (entity.get("text") or "").strip()
        normalized = _normalize_technical_entity(name)
        if (
            entity_type in TECHNICAL_ENTITY_TYPES
            and normalized
            and normalized not in generic
            and normalized not in seen
        ):
            required.append((name, normalized))
            seen.add(normalized)

    if not required:
        return [], []

    quote = evidence.get("quote") or evidence.get("text") or ""
    source_tokens = re.findall(r"[a-z0-9]+(?:[+#]+)?", quote.casefold())
    source_terms = set()
    for start in range(len(source_tokens)):
        for width in range(1, min(4, len(source_tokens) - start) + 1):
            source_terms.add(_normalize_technical_entity(" ".join(source_tokens[start:start + width])))

    matched = [
        original
        for original, normalized in required
        if normalized in source_terms
    ]
    return matched, [original for original, _ in required]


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
})


def _normalize_evidence_match_token(token: str) -> str:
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


def _evidence_content_tokens(text: str) -> set:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return {
        normalized
        for token in tokens
        if token not in _EVIDENCE_MATCH_STOP_WORDS
        for normalized in [_normalize_evidence_match_token(token)]
        if len(normalized) > 1
    }


def _requirement_evidence_coverage(requirement_text: str, evidence_text: str) -> float:
    """Measure content-word coverage; semantic similarity alone never suffices."""
    required = _evidence_content_tokens(requirement_text)
    available = _evidence_content_tokens(evidence_text)
    if not required:
        return 0.0

    # SaaS is a deployment model, not a synonym for an enterprise application.
    # Do not infer it from generic references to enterprise platforms.
    if "saas" in required and "saas" not in available:
        return 0.0

    return len(required & available) / len(required)

