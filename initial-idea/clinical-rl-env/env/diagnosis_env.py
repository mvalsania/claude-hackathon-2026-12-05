"""Diagnosis environment (AgentClinic cases).

One episode = one patient. The agent starts with age, sex and chief complaint and takes actions:
  {"type": "history", "request": "..."}   ask the patient (history, symptoms, past history, social, review of systems)
  {"type": "exam",    "request": "..."}   examine something
  {"type": "test",    "request": "..."}   order a test
  {"type": "diagnose","request": "..."}   commit to a final diagnosis (ends the episode)

Findings come word for word from the case file. A small model only decides which recorded findings answer the
request; it never writes findings. A test the case does not record returns "no result available".

Reward (only at the end): 1 if the diagnosis matches (AI judge, synonyms allowed), else 0,
minus 0.02 per test ordered. No diagnosis within MAX_STEPS actions scores 0.
"""
import json
from pathlib import Path

from llm import call_json

ROOT = Path(__file__).resolve().parent.parent
MAX_STEPS = 15
TEST_COST = 0.02
LOOKUP_MODEL = "claude-haiku-5-5"

ACTION_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["type", "request"],
    "properties": {"type": {"type": "string", "enum": ["history", "exam", "test", "diagnose"]},
                   "request": {"type": "string"}},
}

TASK = ("You are a physician working up a patient. Each turn, take exactly one action: ask about the history, "
        "examine, order one test, or give your final diagnosis. Every test costs a little, so order only what "
        f"changes your thinking. You have at most {MAX_STEPS} actions. The final diagnosis should be one specific "
        "condition.")


def load_cases():
    seen, cases = set(), []
    for f in ["data/samples/epilepsy/workup_cases.jsonl", "data/samples/workup_cases.jsonl"]:
        for line in open(ROOT / f):
            r = json.loads(line)
            if r["id"] not in seen:
                seen.add(r["id"])
                cases.append(r)
    return cases


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + " / "))
        else:
            out[key] = ", ".join(v) if isinstance(v, list) else str(v)
    return out


def lookup(request, findings):
    """Pick which recorded findings answer the request. Returns a list of keys."""
    keys = list(findings)
    schema = {"type": "object", "additionalProperties": False, "required": ["keys"],
              "properties": {"keys": {"type": "array", "items": {"type": "string", "enum": keys}}}}
    out = call_json(
        "You map a clinician's request to the matching entries of a patient record. Return only the entries the "
        "request asks for (a panel such as CBC returns all its entries). Return an empty list if nothing matches.",
        [{"role": "user", "content": f"Request: {request}\nRecord entries: {json.dumps(keys)}"}],
        schema, model=LOOKUP_MODEL, effort="low", max_tokens=2000)
    return [k for k in out["keys"] if k in findings]


class DiagnosisEnv:
    def __init__(self, judge=None):
        self.cases = {c["id"]: c for c in load_cases()}
        self.judge = judge  # callable(truth, guess) -> bool

    def reset(self, case_id):
        self.case = self.cases[case_id]
        self.steps, self.tests = 0, 0
        h = self.case["hidden"]
        self.sources = {"history": flatten(h["history"]), "exam": flatten(h["exam"]), "test": flatten(h["tests"])}
        v = self.case["visible"]
        return f"Patient: {v['demographics']}. Chief complaint: {v['chief_complaint']}. Task: {v['objective']}"

    def step(self, action):
        self.steps += 1
        kind, req = action["type"], action["request"]
        if kind == "diagnose":
            truth = self.case["answer"]["diagnosis"]
            correct = self.judge(truth, req) if self.judge else req.strip().lower() == truth.lower()
            reward = round((1.0 if correct else 0.0) - TEST_COST * self.tests, 3)
            return None, reward, True, {"correct": correct, "truth": truth, "guess": req,
                                        "tests": self.tests, "n_actions": self.steps}
        if kind == "test":
            self.tests += 1
        found = lookup(req, self.sources[kind])
        if found:
            obs = "\n".join(f"{k}: {self.sources[kind][k]}" for k in found)
        else:
            obs = {"test": "No result available for that test.", "exam": "Nothing notable recorded for that exam.",
                   "history": "The patient has nothing to add on that."}[kind]
        if self.steps >= MAX_STEPS:
            return None, 0.0, True, {"correct": False, "truth": self.case["answer"]["diagnosis"], "guess": None,
                                     "tests": self.tests, "n_actions": self.steps}
        return f"[{self.steps}/{MAX_STEPS} actions used]\n{obs}", 0.0, False, {}
