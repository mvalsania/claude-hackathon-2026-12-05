"""Pull epilepsy items out of the open benchmarks on the comparison slide (plus MedQA and AgentClinic).

Input:  data/raw/ (see README for sources)
Output: data/samples/epilepsy/*.jsonl
"""
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "samples" / "epilepsy"
OUT.mkdir(parents=True, exist_ok=True)

# Epilepsy-specific terms (diagnosis, syndromes, antiseizure medications). "seizure" alone is too broad.
STRONG = re.compile(
    r"epilep|antiseizure|anti-seizure|antiepilep|anticonvuls|status epilepticus|dravet|lennox|"
    r"levetiracetam|keppra|lamotrigine|lamictal|valpro|depakote|carbamazepine|tegretol|oxcarbazepine|"
    r"phenytoin|fosphenytoin|lacosamide|zonisamide|clobazam|ethosuximide|cenobamate|brivaracetam|"
    r"perampanel|vigabatrin|felbamate|rufinamide|stiripentol|phenobarbital",
    re.I,
)
SEIZURE = re.compile(r"seizure|convuls", re.I)
DOSING = re.compile(r"\bdos(e|es|ing)\b|\bmg\b|taper|titrat|increase|lower my|wean|maintenance dose|half my", re.I)


def write(name, rows):
    with open(OUT / name, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)}")


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix} / {k}" if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return out


# 1. Multiple-choice decisions: MedQA (USMLE) + EpiGraph's public demo item
mcq, seen = [], set()
for path in sorted(glob.glob(str(RAW / "medqa_epi" / "*.json"))):
    split = Path(path).name.split("_")[0]
    for item in json.load(open(path)).get("rows", []):
        r = item["row"]
        key = r["question"][:300]
        if key in seen:
            continue
        seen.add(key)
        text = r["question"] + " " + json.dumps(r["options"])
        if not (STRONG.search(text) or SEIZURE.search(r["answer"]) or STRONG.search(r["answer"])):
            continue  # skip questions where "seizure" is only a passing mention
        mcq.append({
            "id": f"medqa-{split}-{item['row_idx']}",
            "source": f"MedQA-USMLE-4-options ({split})",
            "license": "CC-BY-4.0 (HF copy); original MedQA MIT",
            "task_type": "mcq",
            "focus": "antiseizure_medication" if STRONG.search(r["answer"]) else "epilepsy",
            "prompt": r["question"],
            "options": r["options"],
            "answer": {"letter": r["answer_idx"], "text": r["answer"]},
        })
mcq.sort(key=lambda r: (r["focus"] != "antiseizure_medication", r["id"]))
for r in json.load(open(RAW / "epigraph_t1_item.json")):
    mcq.insert(0, {
        "id": f"epigraph-{r['id']}",
        "source": "EpiGraph / EpiBench T1 (public demo item)",
        "license": "Apache-2.0",
        "task_type": "mcq",
        "focus": "antiseizure_medication",
        "prompt": r["question"],
        "options": {o[0]: o[3:] for o in r["options"]},
        "answer": {"letter": r["correct_answer"], "text": r["answer"]},
    })
write("mcq.jsonl", mcq)

# 2. Multi-turn workups: AgentClinic cases where seizures are the problem or the key differential
AC_IDS = {6: "syncope vs seizure", 11: "focal seizure", 45: "febrile seizure", 75: "neonatal seizure"}
cases = [json.loads(l) for l in open(RAW / "agentclinic_medqa.jsonl")]
workups = []
for i, why in AC_IDS.items():
    osce = cases[i]["OSCE_Examination"]
    pa = osce["Patient_Actor"]
    workups.append({
        "id": f"agentclinic-{i:03d}",
        "source": "AgentClinic-MedQA",
        "license": "MIT",
        "task_type": "workup",
        "focus": why,
        "visible": {
            "objective": osce.get("Objective_for_Doctor"),
            "demographics": pa.get("Demographics"),
            "chief_complaint": pa.get("Symptoms", {}).get("Primary_Symptom"),
        },
        "hidden": {
            "history": {k: v for k, v in pa.items() if k != "Demographics"},
            "exam": flatten(osce.get("Physical_Examination_Findings", {})),
            "tests": flatten(osce.get("Test_Results", {})),
        },
        "answer": {"diagnosis": osce.get("Correct_Diagnosis")},
    })
write("workup_cases.jsonl", workups)

# 3. Open answers with physician rubrics: HealthBench conversations about epilepsy or antiseizure drugs
rubric = []
for line in open(RAW / "healthbench.jsonl"):
    r = json.loads(line)
    if not STRONG.search(json.dumps(r["prompt"], ensure_ascii=False)):
        continue
    rubric.append({
        "id": f"healthbench-{r['prompt_id']}",
        "source": "HealthBench (oss_eval)",
        "license": "MIT",
        "task_type": "rubric",
        "tags": r["example_tags"],
        "about_dosing": bool(DOSING.search(r["prompt"][-1]["content"])),
        "conversation": r["prompt"],
        "answer": {"rubric": [{
            "criterion": c["criterion"],
            "points": c["points"],
            "axis": next((t.split(":", 1)[1] for t in c["tags"] if t.startswith("axis:")), None),
        } for c in r["rubrics"]]},
    })
write("rubric_open.jsonl", rubric)

# 4. Titration grader templates (not epilepsy): PhysicianBench tasks whose checkpoints grade a dose schedule.
#    The patient data sits in a Stanford EHR image, so only the task text and checkpoint specs are kept.
PB = RAW / "physicianbench"
templates = []
for task in ["snri_to_ssri_titration", "methadone_taper", "opioid_taper_chronic_pain", "trd_augmentation", "ssri_intolerance_switch"]:
    grader = (PB / f"{task}__tests__test_outputs.py").read_text()
    templates.append({
        "id": f"physicianbench-{task}",
        "source": "PhysicianBench (HealthRex, Stanford)",
        "license": "Apache-2.0",
        "task_type": "titration_template",
        "instruction": (PB / f"{task}__instruction.md").read_text(),
        "checkpoints": re.findall(r"^(?:-|\d+\.) (cp\d+_[^\n]+)", grader, re.M),
        # LLM-judge rubrics are the `rubric = """..."""` strings inside each checkpoint test
        "judge_rubrics": [s.strip() for s in re.findall(r'rubric = """(.*?)"""', grader, re.S)],
    })
write("titration_templates.jsonl", templates)
