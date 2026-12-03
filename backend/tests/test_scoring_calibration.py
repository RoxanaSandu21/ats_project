import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.nlp_service import (
    _assess_evidence,
    _combine_component_assessments,
    _extract_professional_software_experience,
    _assess_requirement_components,
    _split_requirement_components,
    _evidence_support_level,
    _group_job_requirements,
    _priority,
    _job_exclusion_reason,
    evaluate_bias,
    extract_job_criteria,
)


class ComponentScoringTests(unittest.TestCase):
    def test_splits_source_control_issue_tracking_and_testing(self):
        components = _split_requirement_components(
            "Experience using source control systems, issue tracking tools, "
            "and automated testing practices."
        )
        self.assertEqual(
            components,
            [
                "source control systems",
                "issue tracking tools",
                "automated testing practices",
            ],
        )

    def test_splits_docker_and_kubernetes_without_treating_them_as_synonyms(self):
        components = _split_requirement_components(
            "Experience with containerized environments such as Docker and Kubernetes."
        )
        self.assertEqual(len(components), 2)
        self.assertIn("Docker", components[0])
        self.assertEqual(components[1], "Kubernetes")

    def test_does_not_split_degree_or_language_criteria(self):
        self.assertEqual(
            _split_requirement_components(
                "Bachelor's degree in Computer Science, Engineering, Mathematics, or a related field."
            ),
            [],
        )
        self.assertEqual(
            _split_requirement_components(
                "Excellent understanding of English spoken and written."
            ),
            [],
        )

    def test_splits_short_java_spring_and_microservices_enumerations(self):
        self.assertEqual(
            _split_requirement_components(
                "Strong experience with Java and Spring-based application development."
            ),
            ["Java", "Spring-based application development"],
        )
        self.assertEqual(
            _split_requirement_components(
                "Experience with microservices and distributed systems."
            ),
            ["microservices", "distributed systems"],
        )

    def test_does_not_turn_long_responsibility_prose_into_components(self):
        requirement = (
            "This role involves building and enhancing backend services, APIs, "
            "integrations, and user-facing functionality while maintaining high "
            "standards of quality, security, scalability, and reliability."
        )
        self.assertEqual(_split_requirement_components(requirement), [])
        self.assertEqual(
            _split_requirement_components(
                "Building and enhancing backend services and integrations."
            ),
            [],
        )

    def test_does_not_split_action_or_commitment_statements(self):
        self.assertEqual(
            _split_requirement_components(
                "Write maintainable, testable, and well-documented code."
            ),
            [],
        )
        self.assertEqual(
            _split_requirement_components(
                "Willingness to learn new technologies and business domains."
            ),
            [],
        )

    def test_grouped_it_support_capability_is_not_redecomposed(self):
        requirement = {
            "requirement": "Troubleshooting and incident management",
            "group_key": "incident_and_troubleshooting",
            "source_details": [
                {"requirement": "Troubleshooting experience in a support environment"},
                {"requirement": "Incident logging and tracking"},
            ],
        }
        self.assertIsNone(_assess_requirement_components(requirement, [], None))

    def test_jane_style_java_spring_action_is_full_when_both_are_present(self):
        import torch

        class FixedEmbeddingModel:
            def encode(self, texts, **kwargs):
                return torch.ones((len(texts), 4), dtype=torch.float32)

        requirement = {
            "requirement": "Strong experience with Java and Spring-based application development.",
            "group_key": "standalone:java spring development",
            "entities": [
                {"text": "Java", "type": "language"},
                {"text": "Spring Boot", "type": "software"},
            ],
        }
        evidence = [{
            "quote": "Designed and developed backend services using Java 17 and Spring Boot.",
            "text": "Designed and developed backend services using Java 17 and Spring Boot.",
            "evidence_type": "action_statement",
            "entities": [],
        }]

        with patch("services.nlp_service.embedding_model", FixedEmbeddingModel()):
            result = _assess_requirement_components(
                requirement,
                evidence,
                torch.ones((1, 4), dtype=torch.float32),
            )

        self.assertIsNotNone(result)
        self.assertEqual(result["status"], "Full Match")
        self.assertEqual(result["reason"], "all_requirement_components_supported")
        self.assertEqual(result["score"], 80.0)
        self.assertEqual(
            [item["status"] for item in result["components"]],
            ["Full Match", "Full Match"],
        )

    def test_docker_without_kubernetes_is_partial_not_full(self):
        import torch

        class FixedEmbeddingModel:
            def encode(self, texts, **kwargs):
                return torch.ones((len(texts), 4), dtype=torch.float32)

        requirement = {
            "requirement": "Experience with containerized environments such as Docker and Kubernetes.",
            "group_key": "standalone:containerized environments",
            "entities": [
                {"text": "Docker", "type": "software"},
                {"text": "Kubernetes", "type": "software"},
            ],
        }
        evidence = [{
            "quote": "Built and deployed a containerized service using Docker.",
            "text": "Built and deployed a containerized service using Docker.",
            "evidence_type": "action_statement",
            "entities": [],
        }]

        with patch("services.nlp_service.embedding_model", FixedEmbeddingModel()):
            result = _assess_requirement_components(
                requirement,
                evidence,
                torch.ones((1, 4), dtype=torch.float32),
            )

        self.assertIsNotNone(result)
        self.assertEqual(result["status"], "Partial Match")
        self.assertEqual(result["reason"], "component_coverage_partial")
        self.assertEqual(result["score"], 40.0)
        self.assertEqual(
            [item["status"] for item in result["components"]],
            ["Full Match", "Missing"],
        )

    def test_component_points_reflect_coverage_instead_of_fixed_partial_points(self):
        status, reason, points = _combine_component_assessments([
            {"status": "Full Match", "score": 80.0},
            {"status": "Full Match", "score": 80.0},
            {"status": "Missing", "score": 0.0},
        ])
        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "component_coverage_partial")
        self.assertAlmostEqual(points, 53.33, places=2)

    def test_all_components_must_be_supported_for_full_match(self):
        status, reason, points = _combine_component_assessments([
            {"status": "Full Match", "score": 80.0},
            {"status": "Partial Match", "score": 50.0},
        ])
        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "component_coverage_partial")
        self.assertEqual(points, 65.0)


class MinimumExperienceExtractionTests(unittest.TestCase):
    def test_minimum_software_experience_keeps_preferred_priority(self):
        job_description = (
            "Minimum of 3+ years of professional software development "
            "experience is strongly recommended."
        )
        with patch("services.nlp_service.split_into_sentences", return_value=[]):
            with patch("services.nlp_service._unique_entities", return_value=[]):
                criteria, _ = extract_job_criteria(job_description)

        self.assertEqual(len(criteria), 1)
        self.assertEqual(criteria[0]["priority"], "preferred")

    def test_minimum_software_experience_requirement_survives_entity_extraction_failure(self):
        job_description = (
            "Minimum of 3+ years of professional software development "
            "experience is required."
        )
        # Simulate a sentence segmenter / NER path that misses this statement.
        with patch("services.nlp_service.split_into_sentences", return_value=[]):
            with patch("services.nlp_service._unique_entities", return_value=[]):
                criteria, excluded = extract_job_criteria(job_description)

        self.assertEqual(excluded, [])
        duration_criteria = [
            item for item in criteria
            if "3+ years" in item.get("requirement", "").casefold()
        ]
        self.assertEqual(len(duration_criteria), 1)
        self.assertEqual(duration_criteria[0]["priority"], "required")


class ProfessionalExperienceDurationTests(unittest.TestCase):
    def test_jane_style_software_roles_meet_three_year_minimum(self):
        cv = (
            "Experience\n"
            "Software Engineer (Java) | SecureWave Enterprise Software\n"
            "May 2023 - Present\n"
            "Develop and maintain Java backend services.\n"
            "Junior Java Developer | Meridian Digital Systems\n"
            "February 2022 - April 2023\n"
            "Developed REST APIs using Java.\n"
            "Education\n"
        )
        summary = _extract_professional_software_experience(
            cv, today=date(2026, 12, 3)
        )
        self.assertGreaterEqual(summary["months"], 36)
        self.assertEqual(len(summary["role_periods"]), 2)

        evidence = {
            "evidence_type": "calculated_experience_duration",
            "experience_months": summary["months"],
        }
        requirement = {
            "requirement": (
                "Minimum of 3+ years of professional software development "
                "experience is required."
            )
        }
        status, reason, points = _assess_evidence(requirement, evidence, 0.0)
        self.assertEqual(status, "Full Match")
        self.assertEqual(
            reason,
            "computed_professional_software_experience_meets_minimum",
        )
        self.assertEqual(points, 80.0)

    def test_maria_style_software_roles_do_not_count_service_desk_months(self):
        cv = (
            "Experience\n"
            "Software Developer, Continental Automotive – Iași, Romania "
            "March 2023 - April 2025\n"
            "Built Python data-processing tools.\n"
            "Software Engineer (Contract), BinaryTint – Iași, Romania "
            "May 2025 - July 2025\n"
            "Built backend services with FastAPI.\n"
            "Service Desk Analyst, SCC – Iași, Romania June 2026 - Present\n"
            "Troubleshot enterprise endpoints.\n"
            "Education\n"
        )
        summary = _extract_professional_software_experience(
            cv, today=date(2026, 12, 3)
        )
        self.assertEqual(summary["months"], 29)
        self.assertEqual(len(summary["role_periods"]), 2)

        evidence = {
            "evidence_type": "calculated_experience_duration",
            "experience_months": summary["months"],
        }
        requirement = {
            "requirement": (
                "Minimum of 3+ years of professional software development "
                "experience is required."
            )
        }
        status, reason, points = _assess_evidence(requirement, evidence, 0.0)
        self.assertEqual(status, "Partial Match")
        self.assertEqual(
            reason,
            "computed_professional_software_experience_below_minimum",
        )
        self.assertEqual(points, 40.28)

    def test_roxana_style_developer_role_counts_but_internship_does_not(self):
        cv = (
            "Experience\n"
            "Junior Java Developer\n"
            "Endava\n"
            "September 2025 - Present\n"
            "Software Engineer Intern\n"
            "Continental Automotive Iași\n"
            "July 2023 - September 2023\n"
            "Mathematics Teacher\n"
            "Matematica.md\n"
            "December 2021 - June 2024\n"
            "Education\n"
        )
        summary = _extract_professional_software_experience(
            cv, today=date(2026, 12, 3)
        )
        # The 3-month internship is retained in the CV evidence, but is not
        # counted as regular professional experience for a 3-year minimum.
        self.assertEqual(summary["months"], 16)
        self.assertEqual(len(summary["role_periods"]), 1)

    def test_zero_qualifying_software_experience_is_missing_not_partial(self):
        evidence = {
            "evidence_type": "calculated_experience_duration",
            "experience_months": 0,
        }
        requirement = {
            "requirement": (
                "Minimum of 3+ years of professional software development "
                "experience is required."
            )
        }
        status, reason, points = _assess_evidence(requirement, evidence, 0.0)
        self.assertEqual(status, "Missing")
        self.assertEqual(reason, "no_dated_professional_software_roles_found")
        self.assertEqual(points, 0.0)

    def test_non_software_employment_is_not_counted(self):
        cv = (
            "Experience\n"
            "KYC Business Specialist\n"
            "Concentrix\n"
            "June 2025 - Present\n"
            "Education\n"
        )
        summary = _extract_professional_software_experience(
            cv, today=date(2026, 12, 3)
        )
        self.assertEqual(summary["months"], 0)
        self.assertEqual(summary["role_periods"], [])


class EducationInferenceTests(unittest.TestCase):
    REQUIREMENT = (
        "Bachelor's degree in Computer Science, Engineering, Mathematics, "
        "or a related field, or equivalent practical experience is strongly recommended."
    )

    def test_completed_etti_microelectronics_programme_counts_as_inferred_engineering_bachelor(self):
        quote = (
            "Masters in Modern Signal Processing Techniques (TMPS)\n"
            "Faculty of Electronics, Telecommunications and Information Technology (ETTI)\n"
            "Oct 2025 - present\n"
            "Microelectronics, Optoelectronics, and Nanotechnologies (MON)\n"
            "Faculty of Electronics, Telecommunications and Information Technology (ETTI)\n"
            "Oct 2021 - July 2025"
        )
        evidence = {
            "label": "Education",
            "quote": quote,
            "text": quote,
            "evidence_type": "context",
        }

        self.assertEqual(_evidence_support_level(self.REQUIREMENT, evidence), "inferred")
        status, reason, points = _assess_evidence(
            {"requirement": self.REQUIREMENT, "priority": "preferred"},
            evidence,
            0.0,
        )
        self.assertEqual(status, "Full Match")
        self.assertEqual(
            reason,
            "inferred_bachelor_from_completed_relevant_university_study",
        )
        self.assertEqual(points, 80.0)

    def test_ongoing_masters_programme_is_not_inferred_as_completed_bachelors(self):
        quote = (
            "Masters in Modern Signal Processing Techniques (TMPS)\n"
            "Faculty of Electronics, Telecommunications and Information Technology (ETTI)\n"
            "Oct 2025 - present"
        )
        evidence = {"quote": quote, "text": quote, "evidence_type": "context"}
        self.assertEqual(_evidence_support_level(self.REQUIREMENT, evidence), "none")

    def test_three_academic_year_engineering_bachelors_programme_is_inferred(self):
        quote = (
            "Microelectronics\\n"
            "Faculty of Electronics, Telecommunications and Information Technology\\n"
            "Oct 2021 - July 2024"
        )
        evidence = {"quote": quote, "text": quote, "evidence_type": "context"}
        self.assertEqual(_evidence_support_level(self.REQUIREMENT, evidence), "inferred")

    def test_short_engineering_course_is_not_inferred_as_a_bachelors_degree(self):
        quote = (
            "Microelectronics and Optoelectronics\n"
            "Faculty of Electronics, Telecommunications and Information Technology\n"
            "Oct 2024 - July 2025"
        )
        evidence = {"quote": quote, "text": quote, "evidence_type": "context"}
        self.assertEqual(_evidence_support_level(self.REQUIREMENT, evidence), "none")


class RequirementDeduplicationTests(unittest.TestCase):
    @staticmethod
    def make_requirement(text):
        priority, priority_source = _priority(text, "qualification")
        return {
            "requirement": text,
            "source_text": text,
            "category": "soft skill",
            "criterion_type": "qualification",
            "priority": priority,
            "priority_source": priority_source,
            "entities": [],
        }

    def test_high_level_role_summary_is_not_scored_as_an_extra_requirement(self):
        reason = _job_exclusion_reason(
            "This role involves building backend services, APIs, integrations, and "
            "user-facing functionality while maintaining quality, security, scalability, and reliability."
        )
        self.assertIn("High-level role summary", reason)

    def test_duplicate_problem_solving_criteria_are_grouped_once(self):
        grouped = _group_job_requirements([
            self.make_requirement("Strong problem-solving and debugging skills."),
            self.make_requirement("Strong analytical and problem-solving skills."),
        ])
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0]["group_key"], "problem_solving_and_debugging")
        self.assertEqual(len(grouped[0]["source_statements"]), 2)

    def test_detailed_and_generic_cross_functional_collaboration_are_grouped_once(self):
        grouped = _group_job_requirements([
            self.make_requirement(
                "Collaborate closely with Product Management, QA, DevOps, and other engineering teams."
            ),
            self.make_requirement(
                "Ability to work effectively in a collaborative, cross-functional environment."
            ),
        ])
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0]["group_key"], "cross_functional_collaboration")
        self.assertEqual(len(grouped[0]["source_statements"]), 2)

    def test_debugging_action_with_concrete_issue_is_direct_problem_solving_evidence(self):
        evidence = {
            "quote": "Debugged Java application defects and resolved production errors.",
            "text": "Debugged Java application defects and resolved production errors.",
            "evidence_type": "action_statement",
        }
        self.assertEqual(
            _evidence_support_level("Analytical problem-solving and debugging", evidence),
            "direct",
        )

    def test_problem_solving_claim_without_example_is_only_contextual(self):
        evidence = {
            "quote": "Strong analytical and problem-solving skills.",
            "text": "Strong analytical and problem-solving skills.",
            "evidence_type": "skills_list",
        }
        self.assertEqual(
            _evidence_support_level("Analytical problem-solving and debugging", evidence),
            "contextual",
        )


class BiasIndicatorSemanticsTests(unittest.TestCase):
    def test_clean_lexical_scan_is_not_reported_as_low_bias(self):
        result = evaluate_bias("Resume\nSoftware Engineer\nJava and Python")
        self.assertEqual(result["bias_level"], "Not assessed")
        self.assertFalse(result["fairness_assessed"])
        self.assertEqual(result["indicator_status"], "No configured text indicators detected")

    def test_flagged_personal_data_requests_review_without_claiming_bias_measurement(self):
        result = evaluate_bias("Resume\nMarried\nSoftware Engineer")
        self.assertEqual(result["bias_level"], "Review needed")
        self.assertFalse(result["fairness_assessed"])
        self.assertEqual(result["risk_score_factors"], 1)


if __name__ == "__main__":
    unittest.main()
