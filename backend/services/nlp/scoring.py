import re
from typing import Dict, List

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
        is_education_requirement = _is_education_requirement(
            grouped_assessment_requirement.get("requirement", "")
        )
        candidate_indices = [
            index for index, item in enumerate(evidence)
            if item.get("evidence_type") not in (
                "heading_or_title", "calculated_experience_duration", "education_entry"
            )
        ]
        if is_education_requirement:
            # Degree criteria should be compared against education records first.
            # Do not let generic paragraph retrieval or unrelated CV sections win.
            education_profile = _education_requirement_profile(
                grouped_assessment_requirement.get("requirement", "")
            )
            candidate_indices = [
                index for index, item in enumerate(evidence)
                if item.get("evidence_type") == "education_entry"
            ]
            if education_profile["allows_equivalent_experience"]:
                candidate_indices.extend(
                    index for index, item in enumerate(evidence)
                    if item.get("evidence_type") == "calculated_experience_duration"
                )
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

            combined_evidence, combined_similarity = (
                (None, 0.0) if is_education_requirement else
                _aggregate_relevant_evidence(
                    evidence,
                    [float(value.item()) for value in best_similarity_per_evidence],
                )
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

            component_assessment = (
                None if is_education_requirement else
                _assess_requirement_components(
                    grouped_assessment_requirement,
                    evidence,
                    evidence_embeddings,
                    entity_embeddings,
                    entity_indices,
                )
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

        if strength == "equivalent_professional_experience_requires_human_review":
            note = (
                "The CV documents professional software-development experience that may be relevant "
                "to the job's equivalent-experience alternative. The CV does not establish a formal "
                "degree equivalency, so this is a Partial Match requiring human review."
            )
        elif strength == "no_equivalent_professional_experience_found":
            note = "No qualifying dated professional software-development employment was identified as an alternative to the requested degree."
        elif strength == "education_level_and_field_match":
            note = "A structured CV education entry matches the requested degree level and field. Review the programme and institution details."
        elif strength == "in_progress_degree_matches_ongoing_requirement":
            note = "The CV identifies an ongoing university programme that matches the requested education level and field."
        elif strength == "inferred_bachelor_from_completed_relevant_university_study":
            note = (
                "The CV identifies a completed, relevant university programme and a dated study period. "
                "Bachelor-level education is inferred from the programme and duration rather than an explicit award title."
            )
        elif strength == "degree_in_progress_not_yet_completed":
            note = "The CV identifies a relevant degree programme, but its completion is not documented."
        elif strength == "education_completion_unknown":
            note = "The CV identifies a relevant programme, but the available text does not establish whether it has been completed."
        elif strength == "education_level_mismatch":
            note = "The education entry does not establish one of the degree levels requested by the job."
        elif strength == "education_field_mismatch":
            note = "The education entry does not provide sufficient evidence that the field of study matches the job's requirement."
        elif strength == "ongoing_education_not_found":
            note = "The job asks for an ongoing programme, but this education entry does not show that it is currently in progress."
        elif strength == "completed_degree_required":
            note = "The job requires a completed degree, but the CV does not establish completion."
        elif strength == "education_level_not_established":
            note = "The CV shows university-related information, but it does not establish the requested degree level."
        elif strength == "computed_professional_software_experience_below_minimum":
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
