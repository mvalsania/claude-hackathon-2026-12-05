"""Thin wrapper around the Claude API: one JSON-returning call used by the policy and by the judge."""
import json
import anthropic

import os
POLICY_MODEL = os.environ.get("POLICY_MODEL", "claude-opus-5-5")
JUDGE_MODEL = "claude-sonnet-5-5"
_client = anthropic.Anthropic()
USAGE = {"input_tokens": 0, "output_tokens": 0, "calls": 0}


def call_json(system, messages, schema, model=None, effort="medium", max_tokens=8000):
    """Send a conversation and get back a dict that matches `schema` (structured outputs)."""
    r = _client.messages.create(
        model=model or POLICY_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
    )
    USAGE["input_tokens"] += r.usage.input_tokens
    USAGE["output_tokens"] += r.usage.output_tokens
    USAGE["calls"] += 1
    if r.stop_reason == "refusal":
        raise RuntimeError(f"refusal: {r.stop_details}")
    text = next(b.text for b in r.content if b.type == "text")
    return json.loads(text)


def judge_items(question, answer_text, items, model=JUDGE_MODEL):
    """Ask the judge which of `items` (checkpoints) the answer meets. Returns a list of booleans."""
    schema = {"type": "object", "additionalProperties": False, "required": ["verdicts"],
              "properties": {"verdicts": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["item", "met"],
                  "properties": {"item": {"type": "integer"}, "met": {"type": "boolean"}}}}}}
    listing = "\n".join(f"{i}. {c}" for i, c in enumerate(items))
    out = call_json(
        "You grade a clinician's answer against a checklist. Mark an item met only if the answer states it "
        "or clearly does it (numbers may differ by rounding). Be strict and do not reward vague mentions.",
        [{"role": "user", "content": f"Situation:\n{question}\n\nAnswer:\n{answer_text}\n\nChecklist:\n{listing}\n\n"
                                     "Return one verdict per checklist item."}],
        schema, model=model, effort="low")
    met = {v["item"]: v["met"] for v in out["verdicts"]}
    return [bool(met.get(i, False)) for i in range(len(items))]


def judge_same_diagnosis(truth, guess, model=JUDGE_MODEL):
    schema = {"type": "object", "additionalProperties": False, "required": ["same"],
              "properties": {"same": {"type": "boolean"}}}
    out = call_json(
        "You decide whether two diagnoses name the same condition. Synonyms, abbreviations and more specific "
        "forms of the same disease count as the same; a different or broader condition does not.",
        [{"role": "user", "content": f"Reference diagnosis: {truth}\nCandidate diagnosis: {guess}"}],
        schema, model=model, effort="low", max_tokens=2000)
    return out["same"]
