# Clinical RL environment: diagnosis demo

A small reinforcement-learning environment for clinical decision support, built on open benchmark data, plus a local viewer that replays episodes as a conversation between the RL environment and the trainee agent.

## What is in this repo

| Path | What it is |
|---|---|
| `env/diagnosis_env.py` | The environment. `reset(case_id)` returns the patient's age, sex and chief complaint. `step(action)` takes one of `history`, `exam`, `test` or `diagnose` and returns the matching findings from the case record. |
| `env/run_eval.py` | Runs a policy (a Claude model) through all cases and prints the scores. |
| `env/viewer.py`, `env/viewer.html` | Local viewer: one conversation (environment in amber, trainee agent in blue) paced for reading, plus a live reward chart. |
| `env/llm.py` | Claude API calls for the policy, the judge and the record lookup. |
| `data/samples/` | Cases and questions sampled from open benchmarks (see Sources). |
| `data/catalog/` | 6,972 items from the same benchmarks, sorted by clinical decision type (`summary.json` has the counts). |
| `results/` | Saved runs for Claude Opus 5.5 and Claude Haiku 5.5, used by the viewer's replay. |
| `scripts/` | Rebuild the samples and the catalog from the raw benchmark downloads (not included). |

## Reward

- 1 if the final diagnosis matches the reference (an AI judge accepts synonyms), else 0.
- Minus 0.02 per test ordered.
- No diagnosis within 15 actions scores 0.

Findings are copied word for word from the case record. A small model only chooses which recorded findings answer a request; it never writes findings.

## Scores (27 AgentClinic cases, 4 of them seizure-related)

| Policy | Opus 5.5 | Haiku 5.5 |
|---|---|---|
| Diagnose from the chief complaint only | 0.67 (18/27) | 0.52 (14/27) |
| Work up, then diagnose | 0.95 (26/27) | 0.94 (26/27) |
| Tests per case | 0.8 | 1.4 |

The workup is what raises accuracy. Both models come close to the maximum, so harder cases would be needed to show learning.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
python3 env/viewer.py                                   # http://localhost:8774, replay saved runs (no API calls)
.venv/bin/python env/run_eval.py --live --cases 5       # live run shown in the viewer; needs ANTHROPIC_API_KEY
POLICY_MODEL=claude-haiku-5-5 .venv/bin/python env/run_eval.py   # full run with another policy model
```

## Sources and licences

- **AgentClinic** (MIT): diagnosis cases.
- **MedQA USMLE** (CC-BY-4.0, Hugging Face copy).
- **MedCalc-Bench v1.2** (CC-BY-SA-4.0): anything derived from it must keep this licence if published.
- **HealthBench** (MIT).
- **PhysicianBench** (Apache-2.0).
- **EpiGraph** (Apache-2.0): one public demo item.

These test sets are widely published and probably appear in model training data.
