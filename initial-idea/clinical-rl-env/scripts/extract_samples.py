"""Turn raw benchmark downloads into small, RL-ready sample files.

Input:  data/raw/ (AgentClinic, MedCalc-Bench v1.2, MedQA-USMLE-4-options, HealthBench)
Output: data/samples/*.jsonl, one normalized record per line.
"""
import glob
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "samples"
OUT.mkdir(parents=True, exist_ok=True)
random.seed(7)


def write(name, rows):
    with open(OUT / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)}")


def flatten(d, prefix=""):
    """Nested dict -> {"Blood_Tests / Troponin": "..."} so each leaf is one orderable item."""
    out = {}
    for k, v in d.items():
        key = f"{prefix} / {k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return out


# 1. Multi-step workup cases (AgentClinic, MIT) -> the core environment
cases = []
for i, line in enumerate(open(RAW / "agentclinic_medqa.jsonl")):
    osce = json.loads(line)["OSCE_Examination"]
    pa = osce["Patient_Actor"]
    sym = pa.get("Symptoms", {})
    cases.append({
        "id": f"agentclinic-{i:03d}",
        "source": "AgentClinic-MedQA",
        "license": "MIT",
        "task_type": "workup",
        "visible": {
            "objective": osce.get("Objective_for_Doctor"),
            "demographics": pa.get("Demographics"),
            "chief_complaint": sym.get("Primary_Symptom"),
        },
        "hidden": {
            "history": {k: v for k, v in pa.items() if k not in ("Demographics",)},
            "exam": flatten(osce.get("Physical_Examination_Findings", {})),
            "tests": flatten(osce.get("Test_Results", {})),
        },
        "answer": {"diagnosis": osce.get("Correct_Diagnosis")},
    })
write("workup_cases.jsonl", random.sample(cases, 25))
write("workup_cases_all.jsonl", cases)

# 2. Clinical calculators (MedCalc-Bench v1.2, CC-BY-SA-4.0) -> verifiable numeric reward
by_calc = {}
for path in sorted(glob.glob(str(RAW / "medcalc_rows*.json"))):
    for item in json.load(open(path))["rows"]:
        r = item["row"]
        by_calc.setdefault(r["Calculator Name"], []).append(r)
calc_rows = []
for name, rows in sorted(by_calc.items()):
    r = random.choice(rows)
    calc_rows.append({
        "id": f"medcalc-{r['Row Number']}",
        "source": "MedCalc-Bench-v1.2",
        "license": "CC-BY-SA-4.0",
        "task_type": "calculator",
        "calculator": name,
        "category": r["Category"],
        "output_type": r["Output Type"],
        "prompt": f"{r['Patient Note']}\n\n{r['Question']}",
        "answer": {
            "value": r["Ground Truth Answer"],
            "lower": r["Lower Limit"],
            "upper": r["Upper Limit"],
            "explanation": r["Ground Truth Explanation"],
        },
    })
write("calculators.jsonl", calc_rows)

# 3. Single-turn decisions (MedQA USMLE, CC-BY-4.0 on HF) -> exact-match reward
DECISION = re.compile(r"most likely diagnosis|next (best )?step|most appropriate (next step|treatment|management|pharmacotherapy)", re.I)
mcq = [item["row"] for path in sorted(glob.glob(str(RAW / "medqa_rows*.json"))) for item in json.load(open(path))["rows"]]
mcq = [r for r in mcq if DECISION.search(r["question"])]
write("mcq_decisions.jsonl", [{
    "id": f"medqa-test-{i:03d}",
    "source": "MedQA-USMLE-4-options",
    "license": "CC-BY-4.0 (HF); original MedQA MIT",
    "task_type": "mcq",
    "prompt": r["question"],
    "options": r["options"],
    "answer": {"letter": r["answer_idx"], "text": r["answer"]},
} for i, r in enumerate(mcq[:40])])

# 4. Rubric-graded open answers (HealthBench, MIT) -> LLM-judge reward
hb = []
for line in open(RAW / "healthbench.jsonl"):
    r = json.loads(line)
    tags = set(r["example_tags"])
    if len(r["prompt"]) == 1 and ("physician_agreed_category:health-professional" in tags
                                  or "theme:emergency_referrals" in tags):
        hb.append(r)
hb = random.sample(hb, 30)
write("rubric_open.jsonl", [{
    "id": f"healthbench-{r['prompt_id']}",
    "source": "HealthBench (oss_eval)",
    "license": "MIT",
    "task_type": "rubric",
    "tags": r["example_tags"],
    "prompt": r["prompt"][0]["content"],
    "answer": {"rubric": [{"criterion": c["criterion"], "points": c["points"],
                           "axis": next((t.split(":")[1] for t in c["tags"] if t.startswith("axis:")), None)}
                          for c in r["rubrics"]]},
} for r in hb])
