import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.nlp_service import (
    _aggregate_relevant_evidence,
    _assess_evidence,
    _explicit_technical_entity_matches,
    extract_cv_evidence,
)


class JavaTechnicalEntityScoringTests(unittest.TestCase):
    def test_generic_software_word_is_not_treated_as_a_named_technology(self):
        requirement = {
            "requirement": "software-related knowledge",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [{"text": "software", "type": "software"}],
        }
        evidence = {
            "quote": "Master's in Software Development and Business Information Systems",
            "text": "Master's in Software Development and Business Information Systems",
            "evidence_type": "context_window",
        }

        matched, required = _explicit_technical_entity_matches(requirement, evidence)

        self.assertEqual(matched, [])
        self.assertEqual(required, [])

    def test_grouped_id11_troubleshooting_does_not_match_software_degree_text(self):
        requirement = {
            "requirement": "Troubleshooting and incident management",
            "category": "technical skill",
            "criterion_type": "responsibility",
            "group_key": "incident_and_troubleshooting",
            "entities": [
                {"text": "software", "type": "software"},
                {"text": "SCC service desk tool", "type": "tool"},
            ],
        }
        evidence = {
            "label": "Education",
            "quote": "Master's in Software Development and Business Information Systems",
            "text": "Master's in Software Development and Business Information Systems",
            "evidence_type": "context_window",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.90)

        self.assertEqual(status, "Missing")
        self.assertEqual(reason, "retrieved_passage_lacks_sufficient_support")
        self.assertEqual(points, 0.0)

    def test_grouped_id11_still_accepts_contextual_software_debugging(self):
        requirement = {
            "requirement": "Troubleshooting and incident management",
            "category": "technical skill",
            "criterion_type": "responsibility",
            "group_key": "incident_and_troubleshooting",
            "entities": [{"text": "SCC service desk tool", "type": "tool"}],
        }
        evidence = {
            "label": "Project responsibility",
            "quote": "Performed troubleshooting of application bugs during software development.",
            "text": "Performed troubleshooting of application bugs during software development.",
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.45)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "contextual_transferable_evidence")
        self.assertEqual(points, 50.0)

    def test_java_in_skills_list_remains_partial_without_embedding_cutoff(self):
        requirement = {
            "requirement": "Java development knowledge",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [{"text": "Java", "type": "language"}],
        }
        evidence = {
            "label": "Languages",
            "quote": "Languages: C++, C, Java, JavaScript, TypeScript, Python",
            "text": "Languages: C++, C, Java, JavaScript, TypeScript, Python",
            "evidence_type": "skills_list",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.18)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "named_skill_list_without_proficiency_depth")
        self.assertEqual(points, 50.0)

    def test_java_does_not_match_javascript(self):
        requirement = {
            "requirement": "Java development knowledge",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [{"text": "Java", "type": "language"}],
        }
        evidence = {
            "label": "Languages",
            "quote": "Languages: JavaScript, TypeScript",
            "text": "Languages: JavaScript, TypeScript",
            "evidence_type": "skills_list",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.95)

        self.assertEqual(status, "Missing")
        self.assertEqual(reason, "no_exact_named_technical_entity_evidence")
        self.assertEqual(points, 0.0)

    def test_spring_boot_and_springboot_are_equivalent(self):
        requirement = {
            "requirement": "Spring Boot experience",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [{"text": "Spring Boot", "type": "software"}],
        }
        evidence = {
            "label": "Frameworks",
            "quote": "Frameworks and libraries: SpringBoot, React.js, Node.js",
            "text": "Frameworks and libraries: SpringBoot, React.js, Node.js",
            "evidence_type": "skills_list",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.21)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "named_skill_list_without_proficiency_depth")
        self.assertEqual(points, 50.0)

    def test_project_action_with_all_named_technologies_can_be_full(self):
        requirement = {
            "requirement": "Develop applications using Java and Spring Boot",
            "category": "technical skill",
            "criterion_type": "responsibility",
            "entities": [
                {"text": "Java", "type": "language"},
                {"text": "Spring Boot", "type": "software"},
            ],
        }
        evidence = {
            "label": "Interview Management project",
            "quote": "Built a web application using Java 21 and Spring Boot with JPA and REST API.",
            "text": "Built a web application using Java 21 and Spring Boot with JPA and REST API.",
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.28)

        self.assertEqual(status, "Full Match")
        self.assertEqual(reason, "explicit_named_technical_skills_in_action_evidence")
        self.assertEqual(points, 80.0)



    def test_present_tense_cv_bullets_are_classified_as_action_evidence(self):
        cv_text = "\n".join([
            "• Design and maintain backend services using Java and Spring Boot.",
            "• Collaborate with Product Management, QA, DevOps, and engineering teams.",
            "• Participate in technical design discussions and code reviews.",
            "• Write unit tests and produce maintainable, well-documented code.",
        ])

        with patch("services.nlp_service._unique_entities", return_value=[]):
            evidence = extract_cv_evidence(cv_text)

        expected = {
            "Design and maintain backend services using Java and Spring Boot.",
            "Collaborate with Product Management, QA, DevOps, and engineering teams.",
            "Participate in technical design discussions and code reviews.",
            "Write unit tests and produce maintainable, well-documented code.",
        }
        exact_bullets = {
            item["text"]: item["evidence_type"]
            for item in evidence
            if item["text"] in expected
        }
        self.assertEqual(len(exact_bullets), 4)
        self.assertTrue(all(kind == "action_statement" for kind in exact_bullets.values()))

    def test_close_collaboration_action_evidence_can_be_full(self):
        requirement = {
            "requirement": (
                "Collaborate closely with Product Management, QA, DevOps, and other "
                "engineering teams to deliver high-quality solutions."
            ),
            "category": "job criterion",
            "criterion_type": "responsibility",
            "entities": [],
        }
        evidence = {
            "quote": (
                "Collaborate with Product Management, QA, DevOps, and other engineering "
                "teams to deliver features and resolve technical issues."
            ),
            "text": (
                "Collaborate with Product Management, QA, DevOps, and other engineering "
                "teams to deliver features and resolve technical issues."
            ),
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.928)

        self.assertEqual(status, "Full Match")
        self.assertEqual(reason, "lexical_overlap_in_action_evidence")
        self.assertEqual(points, 80.0)

    def test_code_quality_action_with_synonymous_verb_can_be_full(self):
        requirement = {
            "requirement": "Write maintainable, testable, and well-documented code.",
            "category": "soft skill",
            "criterion_type": "responsibility",
            "entities": [],
        }
        evidence = {
            "quote": (
                "Produce maintainable, testable, secure, and well-documented code, "
                "following established coding standards."
            ),
            "text": (
                "Produce maintainable, testable, secure, and well-documented code, "
                "following established coding standards."
            ),
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.825)

        self.assertEqual(status, "Full Match")
        self.assertEqual(reason, "lexical_overlap_in_action_evidence")
        self.assertEqual(points, 80.0)

    def test_rest_api_action_is_direct_even_without_a_gliner_entity(self):
        requirement = {
            "requirement": "Experience building and consuming REST APIs.",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [],        }        evidence = {            "quote": "Implemented REST APIs for certificate creation and revocation workflows.",
            "text": "Implemented REST APIs for certificate creation and revocation workflows.",
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.738)

        self.assertEqual(status, "Full Match")
        self.assertEqual(reason, "direct_source_grounded_task_evidence")
        self.assertEqual(points, 80.0)

    def test_production_troubleshooting_does_not_require_helpdesk_context(self):
        requirement = {
            "requirement": "Experience troubleshooting production environments.",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [],
        }
        evidence = {
            "quote": (
                "Troubleshoot and resolve functional issues in development, staging, "
                "and production environments; investigate root causes of incidents."
            ),
            "text": (
                "Troubleshoot and resolve functional issues in development, staging, "
                "and production environments; investigate root causes of incidents."
            ),
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.752)

        self.assertEqual(status, "Full Match")
        self.assertEqual(reason, "direct_source_grounded_task_evidence")
        self.assertEqual(points, 80.0)

    def test_explicit_ownership_summary_is_partial_context_not_missing(self):
        requirement = {
            "requirement": "Ownership mindset and accountability for delivering results.",
            "category": "qualification",
            "criterion_type": "qualification",
            "entities": [],
        }
        evidence = {
            "quote": (
                "Ownership mindset, accountability, and focus on delivering reliable, "
                "secure, and maintainable software."
            ),
            "text": (
                "Ownership mindset, accountability, and focus on delivering reliable, "
                "secure, and maintainable software."
            ),
            "evidence_type": "context_window",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.905)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "lexical_overlap_in_source_context")
        self.assertEqual(points, 50.0)

    def test_saas_is_not_inferred_from_an_enterprise_platform(self):
        requirement = {
            "requirement": "Experience working on enterprise SaaS platforms.",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [{"text": "SaaS", "type": "software"}],
        }
        evidence = {
            "quote": "Developed backend services for an enterprise platform.",
            "text": "Developed backend services for an enterprise platform.",
            "evidence_type": "action_statement",
            "entities": [],
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.90)

        self.assertEqual(status, "Missing")
        self.assertEqual(reason, "no_exact_named_technical_entity_evidence")
        self.assertEqual(points, 0.0)


    def test_rest_api_action_does_not_skip_other_required_technologies(self):
        requirement = {
            "requirement": "Build REST APIs using Java and Spring Boot.",
            "category": "technical skill",
            "criterion_type": "responsibility",
            "entities": [
                {"text": "REST APIs", "type": "technical skill"},
                {"text": "Java", "type": "language"},
                {"text": "Spring Boot", "type": "software"},
            ],
        }
        evidence = {
            "quote": "Implemented REST APIs using Java for certificate workflows.",
            "text": "Implemented REST APIs using Java for certificate workflows.",
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.85)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "partial_named_technical_skill_overlap")
        self.assertEqual(points, 50.0)


    def test_project_action_window_links_tools_used_to_the_project(self):
        cv_text = "\n".join([
            "Projects",
            "Interview Management – Recruiter Support Web Application",
            "◦ Built a web application for recruiters to schedule and manage interviews, assign tests and questions, and evaluate candidates through automated score calculation based on interview performance.",
            "◦ Tools Used: Java 21, Spring Boot, HTML, CSS, JavaScript, JPA, REST API",
        ])

        with patch("services.nlp_service._unique_entities", return_value=[]):
            evidence = extract_cv_evidence(cv_text)

        project_evidence = [
            item for item in evidence
            if "Built a web application" in item["text"]
            and "Java 21" in item["text"]
            and "Spring Boot" in item["text"]
        ]
        self.assertTrue(project_evidence)
        self.assertEqual(project_evidence[0]["evidence_type"], "action_statement")

    def test_java_spring_project_action_can_support_full_technical_match(self):
        requirement = {
            "requirement": "Strong experience with Java and Spring-based application development.",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [
                {"text": "Java", "type": "language"},
                {"text": "Spring", "type": "software"},
            ],
        }
        evidence = {
            "quote": (
                "Built a web application for recruiters to schedule and manage interviews. "
                "Tools Used: Java 21, Spring Boot, HTML, CSS, JavaScript, JPA, REST API"
            ),
            "text": (
                "Built a web application for recruiters to schedule and manage interviews. "
                "Tools Used: Java 21, Spring Boot, HTML, CSS, JavaScript, JPA, REST API"
            ),
            "evidence_type": "action_statement",
            "entities": [],
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.75)

        self.assertEqual(status, "Full Match")
        self.assertEqual(reason, "explicit_named_technical_skills_in_action_evidence")
        self.assertEqual(points, 80.0)


    def test_service_desk_troubleshooting_does_not_prove_production_experience(self):
        requirement = {
            "requirement": "Experience troubleshooting production environments.",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [],
        }
        evidence = {
            "label": "Service Desk Analyst role context",
            "quote": (
                "Service Desk Analyst. Executed automated system diagnostics and OS "
                "performance troubleshooting using PowerShell scripts across enterprise endpoints."
            ),
            "text": (
                "Service Desk Analyst. Executed automated system diagnostics and OS "
                "performance troubleshooting using PowerShell scripts across enterprise endpoints."
            ),
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.90)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "contextual_transferable_evidence")
        self.assertEqual(points, 50.0)


    def test_separate_relevant_cv_passages_are_combined_as_partial_only_context(self):
        evidence = [
            {
                "quote": "Used Git for source control.",
                "text": "Used Git for source control.",
                "evidence_type": "action_statement",
                "entities": [{"text": "Git", "type": "tool"}],
            },
            {
                "quote": "Tracked work items and defects in JIRA.",
                "text": "Tracked work items and defects in JIRA.",
                "evidence_type": "action_statement",
                "entities": [{"text": "JIRA", "type": "tool"}],
            },
            {
                "quote": "Configured Jenkins pipelines for test execution.",
                "text": "Configured Jenkins pipelines for test execution.",
                "evidence_type": "action_statement",
                "entities": [{"text": "Jenkins", "type": "tool"}],
            },
        ]

        combined, similarity = _aggregate_relevant_evidence(
            evidence,
            [0.72, 0.68, 0.61],
        )

        self.assertIsNotNone(combined)
        self.assertEqual(combined["evidence_type"], "context_window")
        self.assertEqual(combined["combined_passages"], 3)
        self.assertIn("Git", combined["quote"])
        self.assertIn("JIRA", combined["quote"])
        self.assertIn("Jenkins", combined["quote"])
        self.assertEqual(
            {item["text"] for item in combined["entities"]},
            {"Git", "JIRA", "Jenkins"},
        )
        self.assertEqual(similarity, 0.72)

    def test_distributed_tool_and_testing_evidence_supports_partial_match(self):
        requirement = {
            "requirement": "Experience with version control, issue tracking, and automated testing.",
            "category": "technical skill",
            "criterion_type": "qualification",
            "entities": [],
        }
        evidence = [
            {
                "quote": "Used Git for source control.",
                "text": "Used Git for source control.",
                "evidence_type": "action_statement",
                "entities": [{"text": "Git", "type": "tool"}],
            },
            {
                "quote": "Tracked work items and defects in JIRA.",
                "text": "Tracked work items and defects in JIRA.",
                "evidence_type": "action_statement",
                "entities": [{"text": "JIRA", "type": "tool"}],
            },
            {
                "quote": "Configured Jenkins pipelines for test execution.",
                "text": "Configured Jenkins pipelines for test execution.",
                "evidence_type": "action_statement",
                "entities": [{"text": "Jenkins", "type": "tool"}],
            },
        ]
        combined, similarity = _aggregate_relevant_evidence(
            evidence,
            [0.75, 0.68, 0.63],
        )
        status, reason, points = _assess_evidence(requirement, combined, similarity)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "lexical_overlap_in_source_context")
        self.assertEqual(points, 50.0)

    def test_team_project_supports_partial_cross_functional_collaboration(self):
        requirement = {
            "requirement": (
                "Collaborate closely with Product Management, QA, DevOps, and other engineering teams."
            ),
            "category": "soft skill",
            "criterion_type": "responsibility",
            "entities": [],
        }
        evidence = {
            "quote": (
                "Worked in a small team on level design and interactive logic, "
                "coordinating shared tasks and regular feedback."
            ),
            "text": (
                "Worked in a small team on level design and interactive logic, "
                "coordinating shared tasks and regular feedback."
            ),
            "evidence_type": "action_statement",
        }

        status, reason, points = _assess_evidence(requirement, evidence, 0.58)

        self.assertEqual(status, "Partial Match")
        self.assertEqual(reason, "contextual_transferable_evidence")
        self.assertEqual(points, 50.0)

    def test_aggregate_requires_multiple_relevant_passages(self):
        evidence = [{
            "quote": "Built REST APIs using Java.",
            "text": "Built REST APIs using Java.",
            "evidence_type": "action_statement",
            "entities": [],
        }]

        combined, similarity = _aggregate_relevant_evidence(evidence, [0.90])

        self.assertIsNone(combined)
        self.assertEqual(similarity, 0.0)

    def test_aggregate_ignores_irrelevant_and_title_only_passages(self):
        evidence = [
            {
                "quote": "Software Engineer",
                "text": "Software Engineer",
                "evidence_type": "heading_or_title",
                "entities": [],
            },
            {
                "quote": "Designed REST APIs using Java.",
                "text": "Designed REST APIs using Java.",
                "evidence_type": "action_statement",
                "entities": [],
            },            {
                "quote": "Enjoys painting and reading.",
                "text": "Enjoys painting and reading.",
                "evidence_type": "context",
                "entities": [],
            },
        ]

        combined, _ = _aggregate_relevant_evidence(evidence, [0.99, 0.80, 0.12])

        self.assertIsNone(combined)


if __name__ == "__main__":
    unittest.main()