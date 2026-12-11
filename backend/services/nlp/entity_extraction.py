import re
from typing import List
from sentence_transformers import SentenceTransformer, util
from gliner import GLiNER

print("[NLP] Loading semantic similarity model...")
embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("[NLP] Loading GLiNER zero-shot extraction model...")
ner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

ENTITY_LABELS = [
    "technical skill", "soft skill", "software", "tool",
    "language", "certification", "methodology", "job responsibility",
    "work experience", "qualification"
]

# These identify employer-provided compensation/perks, not candidate criteria.
# This is deliberately separate from the skill/entity vocabulary.
def _unique_entities(text: str) -> List[dict]:
    if not text.strip():
        return []
    try:
        raw = ner_model.predict_entities(text, ENTITY_LABELS, threshold=0.40)
    except Exception as exc:
        print(f"[NLP] GLiNER extraction warning: {exc}")
        return []
    results, seen = [], set()
    for item in raw:
        value = item.get("text", "").strip()
        label = item.get("label", "other")
        key = (value.casefold(), label)
        if value and key not in seen:
            seen.add(key)
            results.append({
                "text": value,
                "type": label,
                "start": item.get("start"),
                "end": item.get("end")
            })
    return results

