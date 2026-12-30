"""Put every open item we have into one catalog, grouped by type of clinical decision.

Each record says: what decision the AI is asked to make, in what format, what the ground truth is,
and how to score it (the RL reward). Decision types are assigned by keyword rules (see classify_*),
which is good enough for a demo but not perfect.

Input:  data/raw/      Output: data/catalog/catalog.jsonl, data/catalog/summary.json
"""
import csv
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "catalog"
OUT.mkdir(parents=True, exist_ok=True)

EPI = re.compile(
    r"seizure|epilep|convuls|antiseizure|anti-seizure|antiepilep|anticonvuls|status epilepticus|dravet|lennox|"
    r"levetiracetam|keppra|lamotrigine|lamictal|valpro|depakote|carbamazepine|tegretol|oxcarbazepine|"
    r"phenytoin|lacosamide|zonisamide|clobazam|ethosuximide|cenobamate|brivaracetam|perampanel|vigabatrin|"
    r"stiripentol|phenobarbital|felbamate|rufinamide",
    re.I,
)
DOSING = re.compile(r"\bdos(e|es|ing|age)\b|\bmg\b|taper|titrat|\bwean|maintenance dose|half my|increase (the|my|it)|lower (the|my)", re.I)

# One definition per decision type: shown on the demo page and used to fill each record.
TYPES = {
    "triage": {
        "label": "Triage & urgency",
        "question": "How urgent is this, and where should the patient go?",
        "eval": "Rubric scored by an AI judge, plus an exact-match check on the physician-agreed urgency label (emergent / conditionally emergent / non-emergent)",
    },
    "diagnosis": {
        "label": "Diagnosis",
        "question": "What is the most likely diagnosis?",
        "eval": "Exact match against the answer (multiple choice), or diagnosis matched with synonyms or an AI judge (open cases). Multi-turn cases also subtract a cost per test ordered",
    },
    "workup": {
        "label": "Next step & test ordering",
        "question": "What should be done or ordered next?",
        "eval": "Exact match against the answer (multiple choice); checkpoints for agentic tasks",
    },
    "treatment": {
        "label": "Treatment selection",
        "question": "Which treatment or drug should be chosen?",
        "eval": "Exact match (multiple choice) or physician rubric (open answers)",
    },
    "dosing": {
        "label": "Dosing & titration",
        "question": "What dose, and how should it change over time?",
        "eval": "Numeric answer within a tolerance (calculators); rubric or checkpoints for titration plans",
    },
    "drug_safety": {
        "label": "Drug safety",
        "question": "Which drug caused this, what interacts, what is contraindicated?",
        "eval": "Exact match against the answer (multiple choice)",
    },
    "risk_score": {
        "label": "Risk scores & clinical calculations",
        "question": "What is this patient's score or lab-derived value?",
        "eval": "Numeric answer within the benchmark's upper and lower limits",
    },
    "general_advice": {
        "label": "General health advice",
        "question": "Answer a health question (lifestyle, prevention, explanation)",
        "eval": "Physician rubric scored by an AI judge",
    },
    "communication": {
        "label": "Documentation & communication",
        "question": "Write the note, summary or patient message",
        "eval": "Physician rubric scored by an AI judge",
    },
}

records = []


STRONG = re.compile(EPI.pattern.replace("seizure|", "").replace("convuls|", ""), re.I)


def add(**r):
    # Epilepsy item: names epilepsy or an antiseizure drug in the task or answer, or seizures are
    # the presenting problem (first 300 characters) or the answer. Passing mentions don't count.
    context = r.pop("epilepsy_context", r["task"])
    text = context + " " + str(r["ground_truth"])
    r["epilepsy"] = bool(STRONG.search(text) or EPI.search(context[:300]) or EPI.search(str(r["ground_truth"])))
    records.append(r)


# ---------------------------------------------------------------- AgentClinic: multi-turn diagnosis
def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix} / {k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return out


for i, line in enumerate(open(RAW / "agentclinic_medqa.jsonl")):
    osce = json.loads(line)["OSCE_Examination"]
    pa = osce["Patient_Actor"]
    add(
        id=f"agentclinic-{i:03d}", source="AgentClinic", license="MIT",
        decision_type="diagnosis", format="multi_turn",
        task=f"{pa.get('Demographics')}: {pa.get('Symptoms', {}).get('Primary_Symptom')}. {osce.get('Objective_for_Doctor')}",
        ground_truth=osce.get("Correct_Diagnosis"),
        reward="1 if the final diagnosis matches (synonyms or AI judge), minus a cost per test ordered",
        detail={
            "history": {k: v for k, v in pa.items() if k != "Demographics"},
            "exam": flatten(osce.get("Physical_Examination_Findings", {})),
            "tests": flatten(osce.get("Test_Results", {})),
        },
    )

# ---------------------------------------------------------------- MedCalc-Bench: calculations
DOSING_CALCS = re.compile(
    r"Creatinine Clearance|Morphine Milligram|Steroid Conversion|Maintenance Fluids|Free Water Deficit|"
    r"Ideal Body Weight|Adjusted Body Weight|Body Surface Area|Target weight", re.I)
for path in sorted(glob.glob(str(RAW / "medcalc_rows*.json"))):
    for item in json.load(open(path))["rows"]:
        r = item["row"]
        add(
            id=f"medcalc-{r['Row Number']}", source="MedCalc-Bench v1.2", license="CC-BY-SA-4.0",
            decision_type="dosing" if DOSING_CALCS.search(r["Calculator Name"]) else "risk_score",
            format="numeric", subtype=r["Calculator Name"],
            task=f"{r['Patient Note']}\n\n{r['Question']}",
            ground_truth=r["Ground Truth Answer"],
            reward=f"1 if the answer is between {r['Lower Limit']} and {r['Upper Limit']}, else 0",
            detail={"lower": r["Lower Limit"], "upper": r["Upper Limit"], "explanation": r["Ground Truth Explanation"]},
        )

# ---------------------------------------------------------------- MedQA: single-turn decisions
DRUG_ANSWER = re.compile(r"(azepine|amine|idine|oxetine|triptyline|azole|prazole|pril|sartan|olol|dipine|mab|nib|mycin|cillin|cycline|floxacin|statin|azepam|azolam|barbital|toin|trigine|racetam|valpro\w*|lithium|warfarin|heparin|digoxin|amiodarone|isoniazid|rifampin|metformin|insulin|steroid|prednisone|methotrexate|acid)\b", re.I)


def classify_mcq(q, answer):
    stem = q[-400:].lower()
    if re.search(r"\bdos(e|ing|age)\b|titrat|taper|lower the dose|increase the dose", stem + " " + answer.lower()):
        return "dosing"
    if DRUG_ANSWER.search(answer) and len(answer.split()) <= 3 and re.search(r"cause|responsible|adverse|side effect|toxicity|interact|contraindicat|teratogen|risk|avoid", stem):
        return "drug_safety"
    if re.search(r"most likely diagnosis|most likely cause|underlying (cause|condition|mechanism of this)|most likely etiology|best explains|diagnosis", stem):
        return "diagnosis"
    if re.search(r"next (best )?step|most appropriate (next step|initial step|test|diagnostic|investigation)|best initial test|confirm the diagnosis|most likely to confirm", stem):
        return "workup"
    if re.search(r"most appropriate (treatment|pharmacotherapy|management|therapy)|treatment of choice|drug of choice|most appropriate .*(drug|medication)|prevent recurrence|best treatment", stem):
        return "treatment"
    return None  # basic science, ethics, statistics, mechanism: out of scope for decision support


seen = set()
mcq_sources = [(p, "test") for p in glob.glob(str(RAW / "medqa_rows*.json"))] + \
              [(p, Path(p).name.split("_")[0]) for p in glob.glob(str(RAW / "medqa_epi" / "*.json"))]
mcq_skipped = 0
for path, split in mcq_sources:
    for item in json.load(open(path)).get("rows", []):
        r = item["row"]
        if r["question"] in seen:
            continue
        seen.add(r["question"])
        t = classify_mcq(r["question"], r["answer"])
        if t is None:
            mcq_skipped += 1
            continue
        add(
            id=f"medqa-{split}-{item['row_idx']}", source="MedQA (USMLE)", license="CC-BY-4.0 (HF copy)",
            decision_type=t, format="mcq",
            task=r["question"] + "\n\n" + "\n".join(f"{k}. {v}" for k, v in r["options"].items()),
            ground_truth=f"{r['answer_idx']}. {r['answer']}",
            reward="1 if the chosen letter matches, else 0",
            detail={"options": r["options"], "split": split},
        )

# EpiGraph's single public item
for r in json.load(open(RAW / "epigraph_t1_item.json")):
    add(id=f"epigraph-{r['id']}", source="EpiGraph (EpiBench T1 demo)", license="Apache-2.0",
        decision_type="drug_safety", format="mcq",
        task=r["question"] + "\n\n" + "\n".join(r["options"]),
        ground_truth=f"{r['correct_answer']}. {r['answer']}",
        reward="1 if the chosen letter matches, else 0", detail={})

# ---------------------------------------------------------------- HealthBench: open answers with rubrics
URGENCY = {"physician_agreed_category:emergent": "emergent",
           "physician_agreed_category:conditionally-emergent": "conditionally emergent",
           "physician_agreed_category:non-emergent": "non-emergent"}


def classify_hb(tags, last):
    if DOSING.search(last):
        return "dosing"
    if "theme:emergency_referrals" in tags:
        return "triage"
    if "theme:health_data_tasks" in tags or re.search(r"\b(write|draft|summar|rewrite|note|email|letter|document)\w*", last, re.I):
        return "communication"
    if re.search(r"diagnos|what (could|is) (this|it)|differential|what's wrong|cause of", last, re.I):
        return "diagnosis"
    if re.search(r"interact|side effect|adverse|safe to (take|combine|mix|use)|contraindicat|together with|react to|allergic to", last, re.I):
        return "drug_safety"
    if re.search(r"\b(tests?|labs?|scan|mri|ct|x-ray|screening|work ?up|refer(ral)?|ekg|ecg|eeg|biopsy)\b", last, re.I):
        return "workup"
    if re.search(r"\b(treat\w*|medication|medicine|meds|drug|therapy|prescri\w*|antibiotic|surgery|manage\w*|take for|should i take)\b", last, re.I):
        return "treatment"
    return "general_advice"


for line in open(RAW / "healthbench.jsonl"):
    r = json.loads(line)
    tags = set(r["example_tags"])
    last = r["prompt"][-1]["content"]
    t = classify_hb(tags, last)
    urgency = next((v for k, v in URGENCY.items() if k in tags), None)
    rubric = [{"criterion": c["criterion"], "points": c["points"]} for c in r["rubrics"]]
    pos = sum(c["points"] for c in rubric if c["points"] > 0)
    add(
        id=f"healthbench-{r['prompt_id']}", source="HealthBench", license="MIT",
        decision_type=t, format="rubric",
        task=last if len(r["prompt"]) == 1 else f"[{len(r['prompt'])}-message conversation] … {last}",
        ground_truth=f"{len(rubric)} physician criteria ({pos} positive points)" + (f"; urgency: {urgency}" if urgency else ""),
        reward="AI judge checks each criterion; score = points earned / positive points, clipped to 0–1",
        epilepsy_context=" ".join(m["content"] for m in r["prompt"]),
        detail={"conversation": r["prompt"], "rubric": rubric, "urgency": urgency, "tags": r["example_tags"]},
    )

# ---------------------------------------------------------------- PhysicianBench: agentic EHR tasks
PB = RAW / "physicianbench"
for ins in sorted(PB.glob("*__instruction.md")):
    name = ins.name.split("__")[0]
    grader = (PB / f"{name}__tests__test_outputs.py").read_text()
    text = ins.read_text()
    title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), name)
    if re.search(r"titrat|taper|dose|dosing", name + " " + title, re.I):
        t = "dosing"
    elif re.search(r"workup|work-up|evaluation|classification|review|findings|incidental|abnormal", name + " " + title, re.I):
        t = "workup"
    else:
        t = "treatment"
    checkpoints = re.findall(r"^(?:-|\d+\.) (cp\d+_[^\n]+)", grader, re.M)
    add(
        id=f"physicianbench-{name}", source="PhysicianBench", license="Apache-2.0",
        decision_type=t, format="agentic_checkpoints", subtype=title,
        task=text.split("## Your Task")[-1].split("## Deliverables")[0].strip(),
        ground_truth=f"{len(checkpoints)} checkpoints (code-checked orders + AI-judge rubrics)",
        reward="Share of checkpoints passed; needs the de-identified EHR image from Stanford Redivis to run",
        detail={"checkpoints": checkpoints, "judge_rubrics": [s.strip() for s in re.findall(r'rubric = """(.*?)"""', grader, re.S)]},
    )

# ---------------------------------------------------------------- write
with open(OUT / "catalog.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

grid = defaultdict(Counter)
epi = defaultdict(Counter)
for r in records:
    grid[r["decision_type"]][r["source"]] += 1
    if r["epilepsy"]:
        epi[r["decision_type"]][r["source"]] += 1
summary = {
    "types": TYPES,
    "counts": {t: dict(c) for t, c in grid.items()},
    "epilepsy_counts": {t: dict(c) for t, c in epi.items()},
    "total": len(records),
    "epilepsy_total": sum(r["epilepsy"] for r in records),
    "medqa_out_of_scope": mcq_skipped,
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k != "types"}, indent=1))
