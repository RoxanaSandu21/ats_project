import sys
import unittest
from datetime import date
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.nlp_service import (
    _assess_evidence,
    _combine_component_assessments,
    _extract_professional_software_experience,
    _split_requirement_components,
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
        self.assertEqual(summary["months"], 27)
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
        self.assertEqual(points, 60.0)

    def test_roxana_style_developer_role_and_internship_are_counted(self):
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
        self.assertEqual(summary["months"], 17)
        self.assertEqual(len(summary["role_periods"]), 2)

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


if __name__ == "__main__":
    unittest.main()
