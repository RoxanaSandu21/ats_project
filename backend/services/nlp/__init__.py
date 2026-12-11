"""Modular NLP pipeline. Shared helpers are wired once to preserve the original behavior."""
from . import document_processing
from . import entity_extraction
from . import job_analysis
from . import cv_analysis
from . import semantic_matching
from . import evidence_assessment
from . import scoring

# The original service was a single module, so its functions shared one global
# namespace. Populate each focused module with the same helper namespace to
# preserve existing function behavior while keeping the code organized.
_modules = (
    document_processing, entity_extraction, job_analysis, cv_analysis,
    semantic_matching, evidence_assessment, scoring,
)
_shared = {}
for _module in _modules:
    _shared.update({name: value for name, value in vars(_module).items()
                    if not name.startswith("__")})
for _module in _modules:
    vars(_module).update(_shared)

__all__ = [
    "document_processing", "entity_extraction", "job_analysis", "cv_analysis",
    "semantic_matching", "evidence_assessment", "scoring",
]
