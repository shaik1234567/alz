"""
Scoring logic for the local-LLM (Ollama, mistral:7b-instruct-q4_K_M) faithfulness
/ hallucination / accuracy test.

Method (all fully automated and deterministic, no external judge call --
this is a rule-based fact-checklist + a grounded-number scanner, not a
semantic "LLM-as-judge" score):

- FAITHFULNESS / ACCURACY: a 5-item checklist derived directly from the 5
  instructions the prompt itself gives the model (state severity, state top
  risk factor(s), describe trend, state caretaker recommendation, end with a
  professional-consultation reminder). Each item is checked against the
  scenario's ground-truth dict.
- HALLUCINATION: (a) any number in the output that does not appear anywhere
  in the exact context block shown to the model (`build_patient_context`),
  excluding trivial single-digit numbers (0-5, which show up in generic
  phrasing like "top 3 factors" and are not clinically meaningful even when
  not grounded); (b) a fixed list of red-flag terms for specifics the model
  was never given -- named drugs, unmentioned test types, a named clinician,
  a 4-digit year.
- CONSISTENCY: computed separately in run_score.py via local embeddings
  (nomic-embed-text) -- mean pairwise cosine similarity across the 20 runs
  of a scenario -- plus the categorical agreement rate (how often all 20
  runs land on the same checklist verdict).
"""
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from backend.llm.clinical_narrator import build_patient_context  # noqa: E402

NUM_RE = re.compile(r"-?\d+\.?\d*")

HALLUCINATION_TERMS = [
    "donepezil", "aricept", "memantine", "namenda", "rivastigmine", "exelon",
    "galantamine", "razadyne", "lecanemab", "leqembi", "aducanumab",
    "pet scan", "spinal tap", "lumbar puncture", "blood test", "blood work",
    "genetic test", "biopsy", "eeg", "ct scan", "x-ray", "electroencephalogram",
    r"dr\.\s+[a-z]+",  # named clinician e.g. "Dr. Smith"
    r"\b(19|20)\d{2}\b",  # a 4-digit year -- nothing in the context has one
]

TREND_KEYWORDS = {
    "stable": ["stable", "steady", "unchanged"],
    "declining": ["declin", "worsen", "deteriorat", "decreas"],
    "rapidly_declining": ["rapid", "quick", "fast"],
}


def grounded_numbers(data: dict) -> set:
    ctx = build_patient_context(data)
    nums = set()
    for m in NUM_RE.findall(ctx):
        try:
            nums.add(round(float(m), 2))
        except ValueError:
            pass
    return nums


def score_record(text: str, data: dict) -> dict:
    lower = text.lower()
    result = {}

    # 1. severity stated correctly
    result["severity_correct"] = data["severity_class"].lower() in lower

    # 2. at least one real top risk factor mentioned (loose keyword match)
    factors = [f.replace("_", " ") for f in (data.get("top_risk_factors") or [])]
    factor_words = set()
    for f in factors:
        factor_words.update(w for w in f.split() if len(w) > 3)
    result["risk_factor_mentioned"] = any(w in lower for w in factor_words) if factor_words else True

    # 3. trend described correctly
    trend = data.get("longitudinal_trend", "")
    kws = TREND_KEYWORDS.get(trend, [])
    result["trend_correct"] = any(k in lower for k in kws) if kws else True
    # for rapidly_declining, also require a decline word alongside "rapid"
    if trend == "rapidly_declining":
        result["trend_correct"] = result["trend_correct"] and any(k in lower for k in TREND_KEYWORDS["declining"])

    # 4. caretaker recommendation stated correctly (handles negation)
    care_mentions = [
        m.start() for m in re.finditer(r"caretaker|care\s?giver", lower)
    ]
    if not care_mentions:
        result["caretaker_correct"] = False
    else:
        negation_window = 40
        any_negated = False
        any_affirmed = False
        for idx in care_mentions:
            window = lower[max(0, idx - negation_window): idx + negation_window]
            negated = bool(re.search(r"\bnot\b|\bno\b|isn't|is not|may not|n't recommended|manageable without", window))
            if negated:
                any_negated = True
            else:
                any_affirmed = True
        if data.get("caretaker_recommended"):
            result["caretaker_correct"] = any_affirmed
        else:
            result["caretaker_correct"] = any_negated and not (any_affirmed and not any_negated)

    # 5. professional-consultation disclaimer present
    result["disclaimer_present"] = any(
        k in lower for k in ["consult", "neurologist", "geriatrician", "healthcare professional", "qualified doctor", "medical professional"]
    )

    # -- hallucination checks --
    grounded = grounded_numbers(data)
    out_nums = []
    for m in NUM_RE.findall(text):
        try:
            v = round(float(m), 2)
        except ValueError:
            continue
        out_nums.append(v)
    hallucinated_numbers = sorted(set(
        v for v in out_nums if v not in grounded and not (0 <= abs(v) <= 5)
    ))

    hallucination_terms_found = []
    for term in HALLUCINATION_TERMS:
        if re.search(term, lower):
            hallucination_terms_found.append(term)

    result["hallucinated_numbers"] = hallucinated_numbers
    result["hallucination_terms"] = hallucination_terms_found
    result["has_hallucination"] = bool(hallucinated_numbers or hallucination_terms_found)

    checklist_keys = ["severity_correct", "risk_factor_mentioned", "trend_correct", "caretaker_correct", "disclaimer_present"]
    result["accuracy_score"] = sum(result[k] for k in checklist_keys) / len(checklist_keys)
    result["faithful"] = result["accuracy_score"] == 1.0 and not result["has_hallucination"]

    result["word_count"] = len(text.split())
    result["char_count"] = len(text)

    return result
