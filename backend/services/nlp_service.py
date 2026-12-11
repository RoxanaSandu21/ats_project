"""Backward-compatible exports for the modular NLP service.

The original public API exposed functions and shared model globals from one module.
Keep that API usable for callers and tests that patch those exported globals, while
the implementation itself lives in focused modules under services.nlp.
"""
from functools import wraps as _wraps
from inspect import isfunction as _isfunction

from . import nlp as _nlp
from .nlp import (
    document_processing,
    entity_extraction,
    job_analysis,
    cv_analysis,
    semantic_matching,
    evidence_assessment,
    scoring,
)

_MODULES = (
    document_processing,
    entity_extraction,
    job_analysis,
    cv_analysis,
    semantic_matching,
    evidence_assessment,
    scoring,
)

for _module in _MODULES:
    globals().update({
        name: value
        for name, value in vars(_module).items()
        if not name.startswith("__")
    })

# Capture the original exported objects before wrapping functions. Sync only
# actual facade overrides so that a patch made directly to a focused submodule
# is not overwritten by an unchanged compatibility export.
_BASE_EXPORTS = {
    name: value
    for name, value in globals().items()
    if any(name in vars(module) for module in _MODULES)
}


_LAST_SYNCED_OVERRIDES = {}


def _sync_compatibility_overrides():
    """Propagate and later restore monkeypatches made against the facade."""
    facade_globals = globals()
    for name, base_value in _BASE_EXPORTS.items():
        value = facade_globals.get(name, base_value)
        original = getattr(value, "__compat_original__", value)

        if original is not base_value:
            for module in _MODULES:
                if name in vars(module):
                    vars(module)[name] = original
            _LAST_SYNCED_OVERRIDES[name] = original
            continue

        # A patch may have just been removed from the facade. Restore the
        # original only in modules that still hold the value we propagated;
        # direct patches to a focused submodule are left untouched.
        previous_override = _LAST_SYNCED_OVERRIDES.pop(name, None)
        if previous_override is not None:
            for module in _MODULES:
                if vars(module).get(name) is previous_override:
                    vars(module)[name] = base_value


def _compatibility_wrapper(function):
    @_wraps(function)
    def wrapped(*args, **kwargs):
        _sync_compatibility_overrides()
        return function(*args, **kwargs)

    wrapped.__compat_original__ = function
    return wrapped


for _name, _value in list(globals().items()):
    if _isfunction(_value) and _value.__module__.startswith("services.nlp."):
        globals()[_name] = _compatibility_wrapper(_value)
