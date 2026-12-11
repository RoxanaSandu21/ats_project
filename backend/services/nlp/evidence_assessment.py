import re
from typing import Dict, List, Optional, Tuple


_EDUCATION_REQUIREMENT_PATTERN = re.compile(
    r"\b(?:bachelor(?:'s)?|baccalaureate|b\.?\s?sc\.?|b\.?\s?s\.?|b\.?\s?a\.?|"
    r"master(?:'s|s)?|m\.?\s?sc\.?|m\.?\s?s\.?|m\.?\s?a\.?|mba|ph\.?\s?d\.?|"
    r"doctorate|associate(?:'s|s)?|university\s+degree|academic\s+degree|degree\s+in)\b",
    re.IGNORECASE,
)


def _is_education_requirement(requirement_text: str) -> bool:
    """Identify degree/education criteria without classifying unrelated qualifications."""
    return bool(_EDUCATION_REQUIREMENT_PATTERN.search(requirement_text or ""))


def _education_requirement_profile(requirement_text: str) -> dict:
    text = requirement_text or ""
    # Parenthetical examples describe possible cases, not necessarily required
    # degree levels. They are excluded when interpreting the minimum level.
    core_text = re.sub(r"\([^)]*\)", " ", text)
    lowered = core_text.casefold()
    bachelor = bool(re.search(
        r"\b(?:bachelor(?:'s)?|baccalaureate|b\.?\s?sc\.?|b\.?\s?s\.?|b\.?\s?a\.?)\b",
        lowered,
    ))
    master = bool(re.search(
        r"\b(?:master(?:'s|s)?|m\.?\s?sc\.?|m\.?\s?s\.?|m\.?\s?a\.?|mba)\b",
        lowered,
    ))
    doctorate = bool(re.search(r"\b(?:ph\.?\s?d\.?|doctorate)\b", lowered))
    associate = bool(re.search(r"\bassociate(?:'s)?\b", lowered))

    accepted_levels = []
    if bachelor:
        accepted_levels.append("bachelor")
    if master:
        accepted_levels.append("master")
    if doctorate:
        accepted_levels.append("doctorate")
    if associate:
        accepted_levels.append("associate")
    if not accepted_levels:
        accepted_levels = ["bachelor", "master", "doctorate", "associate", "university_study"]

    requires_ongoing = bool(re.search(
        r"\b(ongoing|in progress|currently enrolled|currently pursuing|"
        r"pursuing a degree|first year|studying toward)\b",
        lowered,
    ))
    requires_completed = bool(re.search(
        r"\b(completed|graduated|degree awarded|degree conferred|must hold|hold a degree)\b",
        lowered,
    ))

    field_clause = re.search(
        r"\b(?:degree|diploma)\s+(?:in|of)\s+(.+)$",
        core_text,
        re.IGNORECASE,
    )
    target_fields = []
    if field_clause:
        field_text = re.split(
            r"\b(?:or equivalent|equivalent work experience|is strongly recommended|"
            r"is required|is preferred|would be an advantage|preferred|required)\b|[.;]",
            field_clause.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        field_text = re.sub(r"\([^)]*\)", " ", field_text)
        for field in re.split(r",|\bor\b", field_text, flags=re.IGNORECASE):
            normalized = re.sub(r"^[\s(]*(?:a|an|the)\s+", "", field.strip(" ()"))
            if not normalized:
                continue
            if re.search(
                r"\b(?:related|relevant|technical)\s+fields?\b|"
                r"\bapplicable programming area of study\b",
                normalized,
                re.IGNORECASE,
            ):
                continue
            target_fields.append(normalized)

    return {
        "accepted_levels": accepted_levels,
        "requires_ongoing": requires_ongoing,
        "requires_completed": requires_completed,
        "target_fields": target_fields,
        "allows_related_field": bool(re.search(r"\brelated\s+field\b", lowered)),
        "requires_technical_field": bool(re.search(r"\btechnical\s+fields?\b", lowered)),
        "allows_equivalent_experience": bool(re.search(r"\bequivalent\b", text.casefold())),
    }


def _education_entry_field_matches(
    profile: dict,
    evidence: dict,
    requirement_text: str,
) -> bool:
    source = (evidence.get("source_text") or evidence.get("quote") or evidence.get("text") or "")
    programme = (evidence.get("programme") or "").strip()
    target_fields = profile.get("target_fields") or []

    # The actual programme title is the primary subject evidence. Do not use
    # a faculty/institution name as a substitute for an omitted programme title.
    if target_fields and not programme:
        return False

    normalized_programme = re.sub(r"\s+", " ", programme.casefold())
    if target_fields and any(field.casefold() in normalized_programme for field in target_fields):
        return True

    if profile.get("requires_technical_field"):
        # This is an academic-discipline check, not a technical-skill vocabulary.
        technical_discipline = bool(re.search(
            r"\b(computer|software|information technology|informatics|engineering|"
            r"mathematics|physics|chemistry|electronics|mechanical|mechanics|"
            r"automation|robotics|data science|information systems|telecommunications)\b",
            programme,
            re.IGNORECASE,
        ))
        if technical_discipline:
            return True
        model = globals().get("embedding_model")
        similarity_utility = globals().get("util")
        if model is not None and similarity_utility is not None and programme:
            try:
                vectors = model.encode(
                    ["technical university degree programme", programme],
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                similarity = float(
                    similarity_utility.cos_sim(vectors[0:1], vectors[1:2])[0][0].item()
                )
                if similarity >= 0.52:
                    return True
            except Exception:
                pass
        return False

    # A "related field" is semantic, not a fixed list of degree-name aliases.
    # Compare each requested discipline to the programme separately.
    if profile.get("allows_related_field") and target_fields and programme:
        model = globals().get("embedding_model")
        similarity_utility = globals().get("util")
        if model is not None and similarity_utility is not None:
            try:
                vectors = model.encode(
                    target_fields + [programme],
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                similarities = similarity_utility.cos_sim(
                    vectors[:-1], vectors[-1:]
                )
                if float(similarities.max().item()) >= 0.58:
                    return True
            except Exception:
                # Lexical and deterministic checks remain available if the
                # embedding model cannot produce a field comparison.
                pass
    return not target_fields



def _education_entry_has_completed_university_period(evidence: dict) -> bool:
    """Check that an education entry has an institution and at least 34 completed months."""
    source = evidence.get("source_text") or evidence.get("quote") or ""
    if not _EDUCATION_INSTITUTION_PATTERN.search(source):
        return False
    date_match = _EDUCATION_DATE_RANGE_PATTERN.search(source)
    if date_match is None or date_match.group("end").casefold() in {
        "present", "current", "ongoing"
    }:
        return False
    start_index = _month_year_index(date_match.group("start"))
    end_index = _month_year_index(date_match.group("end"))
    return (
        start_index is not None
        and end_index is not None
        and end_index >= start_index
        and end_index - start_index + 1 >= 34
    )


def _education_entry_has_degree_duration(evidence: dict) -> bool:
    """Infer a bachelor's level only when a programme title and study period are documented."""
    return bool(
        (evidence.get("programme") or "").strip()
        and _education_entry_has_completed_university_period(evidence)
    )


def _education_entry_has_relevant_faculty_context(
    profile: dict,
    evidence: dict,
) -> bool:
    """Find relevant faculty context without treating it as proof of programme subject."""
    source = evidence.get("source_text") or evidence.get("quote") or ""
    target_fields = profile.get("target_fields") or []
    return bool(
        target_fields
        and re.search(r"\b(?:faculty|school|college)\b", source, re.IGNORECASE)
        and any(
            re.search(rf"\b{re.escape(field)}\b", source, re.IGNORECASE)
            for field in target_fields
        )
    )


def _assess_education_evidence(
    requirement: dict,
    evidence: dict,
) -> Optional[Tuple[str, str, float]]:
    """Assess one structured education entry against a degree requirement."""
    requirement_text = requirement.get("requirement", "")
    if not _is_education_requirement(requirement_text):
        return None

    profile = _education_requirement_profile(requirement_text)
    if evidence.get("evidence_type") == "calculated_experience_duration":
        documented_months = float(evidence.get("experience_months", 0) or 0)
        if profile["allows_equivalent_experience"] and documented_months > 0:
            return (
                "Partial Match",
                "equivalent_professional_experience_requires_human_review",
                50.0,
            )
        return "Missing", "no_equivalent_professional_experience_found", 0.0

    if evidence.get("evidence_type") != "education_entry":
        return None

    level = evidence.get("degree_level", "university_study")
    completion = evidence.get("completion_status", "unknown")
    source = evidence.get("source_text") or evidence.get("quote") or ""

    if level == "university_study" and not profile["requires_ongoing"]:
        try:
            inferred = (
                _has_completed_relevant_university_study(source, requirement_text)
                or _education_entry_has_degree_duration(evidence)
            )
        except (NameError, TypeError):
            inferred = _education_entry_has_degree_duration(evidence)
        if inferred:
            level = "bachelor"
        elif completion == "in_progress" and (
            "bachelor" in profile["accepted_levels"]
            or "university_study" in profile["accepted_levels"]
        ):
            # The field can be relevant before the programme is completed. Keep
            # the evidence partial rather than treating an ongoing programme as
            # a completed degree or as no evidence at all.
            level = (
                "bachelor" if "bachelor" in profile["accepted_levels"]
                else "university_study"
            )
        elif (
            completion == "completed"
            and _education_entry_has_completed_university_period(evidence)
            and _education_entry_has_relevant_faculty_context(profile, evidence)
        ):
            return "Partial Match", "education_level_not_established", 50.0
        elif (
            completion == "completed"
            and _education_entry_has_completed_university_period(evidence)
            and not profile.get("target_fields")
        ):
            return "Partial Match", "education_level_not_established", 50.0
        else:
            return "Missing", "education_level_not_established", 0.0

    degree_ranks = {
        "associate": 1,
        "bachelor": 2,
        "master": 3,
        "doctorate": 4,
    }
    required_ranks = [
        degree_ranks[item]
        for item in profile["accepted_levels"]
        if item in degree_ranks
    ]
    level_is_sufficient = (
        level in profile["accepted_levels"]
        or (
            level in degree_ranks
            and required_ranks
            and degree_ranks[level] >= min(required_ranks)
        )
    )
    if not level_is_sufficient:
        return "Missing", "education_level_mismatch", 0.0

    if not _education_entry_field_matches(profile, evidence, requirement_text):
        return "Missing", "education_field_mismatch", 0.0

    if profile["requires_ongoing"]:
        if completion != "in_progress":
            return "Missing", "ongoing_education_not_found", 0.0
        return "Full Match", "in_progress_degree_matches_ongoing_requirement", 80.0

    if profile["requires_completed"] and completion != "completed":
        return "Missing", "completed_degree_required", 0.0

    if completion == "completed":
        if level == "bachelor" and evidence.get("degree_level") == "university_study":
            return "Full Match", "inferred_bachelor_from_completed_relevant_university_study", 80.0
        return "Full Match", "education_level_and_field_match", 80.0

    if completion == "in_progress":
        return "Partial Match", "degree_in_progress_not_yet_completed", 50.0
    return "Partial Match", "education_completion_unknown", 50.0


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
    # Retain a legacy text-only fallback for CVs whose education section cannot
    # be reconstructed into a structured entry. This covers degree alternatives
    # and common abbreviations such as BS/BSc as well as a bachelor's title.
    bachelor_requirement = bool(re.search(
        r"\b(?:bachelor'?s?|baccalaureate|b\.?\s?sc\.?|b\.?\s?s\.?|b\.?\s?a\.?)"
        r"(?:\s+or\s+(?:master'?s?|m\.?\s?sc\.?|m\.?\s?s\.?|m\.?\s?a\.?))?\s+degree\b",
        requirement,
    ))
    if bachelor_requirement:
        degree_match = re.search(
            r"\b(?:bachelor(?:'s)?|baccalaureate|b\.?\s?sc\.?|b\.?\s?s\.?|b\.?\s?a\.?)\b",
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
            # A clearly identified, completed relevant programme is accepted
            # as inferred bachelor's-level evidence, not an explicit award.
            return "inferred"

        # A faculty name and completed date range provide useful context, but
        # are not enough to infer the subject of the candidate's actual programme.
        faculty_field = any(
            re.search(
                rf"\b(?:faculty|school|college)\b[^.\n]{{0,100}}\b{re.escape(field)}\b|"
                rf"\b{re.escape(field)}\b[^.\n]{{0,100}}\b(?:faculty|school|college)\b",
                quote,
                re.IGNORECASE,
            )
            for field in target_fields
        )
        if faculty_field:
            return "contextual"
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
    education_assessment = _assess_education_evidence(requirement, evidence)
    if education_assessment is not None:
        return education_assessment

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
        if item.get("evidence_type") not in ("heading_or_title", "education_entry")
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
                "education_entry",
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

