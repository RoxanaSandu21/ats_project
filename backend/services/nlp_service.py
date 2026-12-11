"""Backward-compatible exports for the NLP service.

Implementation is organized into focused modules under services.nlp.
This facade keeps existing imports (including test imports) working.
"""
from .nlp import document_processing as _document_processing
from .nlp import entity_extraction as _entity_extraction
from .nlp import job_analysis as _job_analysis
from .nlp import cv_analysis as _cv_analysis
from .nlp import semantic_matching as _semantic_matching
from .nlp import evidence_assessment as _evidence_assessment
from .nlp import scoring as _scoring

for _module in (
    _document_processing, _entity_extraction, _job_analysis,
    _cv_analysis, _semantic_matching, _evidence_assessment, _scoring,
):
    globals().update({name: value for name, value in vars(_module).items()
                      if not name.startswith("__")})
