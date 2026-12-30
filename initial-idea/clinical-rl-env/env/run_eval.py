"""Run policies through both environments and print the scores.

    .venv/bin/python env/run_eval.py diagnosis        # oracle, Claude without workup, Claude with workup
    add --live to run one episode at a time (for the viewer), --cases N to run only the first N cases
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
from events import emit, reset as reset_events  # noqa: E402
from diagnosis_env import ACTION_SCHEMA, DiagnosisEnv, TASK as DX_TASK  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
LIVE = "--live" in sys.argv
WORKERS = 1 if LIVE else 10
N_CASES = int(sys.argv[sys.argv.index("--cases") + 1]) if "--cases" in sys.argv else None


# ---------- diagnosis ----------
def diagnosis_episode(case_id, policy):
    env = DiagnosisEnv(judge=llm.judge_same_diagnosis)
    obs, done, steps = env.reset(case_id), False, []
    messages = []
    emit("episode_start", env="diagnosis", policy=policy, model=None if policy == "oracle" else llm.POLICY_MODEL,
         case=case_id, title=env.case["visible"]["chief_complaint"])
    while not done:
        emit("obs", text=obs)
        if policy == "oracle":
            action = {"type": "diagnose", "request": env.case["answer"]["diagnosis"]}
        else:
            messages.append({"role": "user", "content": obs if policy == "claude_workup" else
                             obs + "\n\nGive your final diagnosis now, without any further questions or tests."})
            action = llm.call_json(DX_TASK, messages, ACTION_SCHEMA)
            if policy == "claude_no_workup":
                action["type"] = "diagnose"
            messages.append({"role": "assistant", "content": json.dumps(action)})
        emit("action", text=f"{action['type'].upper()}: {action['request']}")
        obs, reward, done, info = env.step(action)
        if done:
            emit("reward", value=reward, detail={"correct": info["correct"], "truth": info["truth"], "tests": info["tests"]})
        steps.append({"action": action, "observation": obs})
    emit("episode_end", value=reward)
    return {"case": case_id, "policy": policy, "steps": steps, "reward": reward, **info}


def run_diagnosis():
    ids = list(DiagnosisEnv().cases)[:N_CASES]
    results = []
    policies = ["oracle", "claude_no_workup", "claude_workup"] if llm.POLICY_MODEL == "claude-opus-5-5" \
        else ["claude_no_workup", "claude_workup"]
    for policy in policies:
        with ThreadPoolExecutor(WORKERS) as ex:
            results += list(ex.map(lambda c: diagnosis_episode(c, policy), ids))
    suffix = "" if llm.POLICY_MODEL == "claude-opus-5-5" else "_" + llm.POLICY_MODEL
    if N_CASES is None:
        json.dump(results, open(OUT / f"diagnosis_results{suffix}.json", "w"), indent=1)

    print(f"\nDIAGNOSIS ({llm.POLICY_MODEL}): reward = 1 if correct, minus 0.02 per test")
    print(f"{'case':16} {'truth':34} {'no workup':>9} {'workup':>7} tests  workup guess")
    by = {(r["case"], r["policy"]): r for r in results}
    for cid in ids:
        a, b = by[(cid, "claude_no_workup")], by[(cid, "claude_workup")]
        print(f"{cid:16} {a['truth'][:34]:34} {a['reward']:>9} {b['reward']:>7} {b['tests']:>5}  {(b['guess'] or '-')[:50]}")
    for p in policies:
        rs = [r for r in results if r["policy"] == p]
        print(f"{p:17} cases={len(rs)} mean_reward={sum(r['reward'] for r in rs) / len(rs):.3f} "
              f"accuracy={sum(r['correct'] for r in rs)}/{len(rs)} "
              f"mean_tests={sum(r['tests'] for r in rs) / len(rs):.1f} mean_actions={sum(r['n_actions'] for r in rs) / len(rs):.1f}")


if __name__ == "__main__":
    if LIVE:
        reset_events()
    run_diagnosis()
    print("\nAPI usage:", llm.USAGE)
