"""Backward-compatible exports for the modular NLP service."""
from . import nlp as _nlp
from .nlp import document_processing, entity_extraction, job_analysis, cv_analysis
from .nlp import semantic_matching, evidence_assessment, scoring

for _module in (
    document_processing, entity_extraction, job_analysis, cv_analysis,
    semantic_matching, evidence_assessment, scoring,
):
    globals().update({name: value for name, value in vars(_module).items()
                      if not name.startswith("__")})
