# Initial idea: a practice environment for clinical reasoning

This is what the team built for most of the day, before the pivot to Health Navigator: a small reinforcement-learning style environment for clinical decision support, built only on openly licensed benchmark data.

## The idea

- An environment presents a patient case: age, sex and chief complaint.
- An agent (a Claude model) works the case up step by step. Each turn it can ask for history, an exam finding or a test, or commit to a diagnosis.
- The environment answers only from the recorded case, word for word, so nothing is invented.
- The reward is 1 for a correct final diagnosis (a model judge accepts synonyms), minus a small cost per test ordered, so careful workups score higher than both guessing early and ordering everything.
- A local viewer replays each episode as a conversation between the environment and the agent, with a running reward chart.

## Why it was interesting

It turns "is the model good at medicine?" into something measurable: the same cases, the same reward, different policies and models side by side. It also made the trade-off between accuracy and the cost of gathering information visible.

## Code

The working code is in [`clinical-rl-env/`](clinical-rl-env/): the environment, the evaluation runner, the replay viewer, sampled benchmark cases and saved runs. Its own README explains how to run it and lists the scores.

It was built during the hackathon by the team, with most of the code written by teammates [BorisVB](https://github.com/BorisVB) and [Billy1900](https://github.com/Billy1900), and is included here with their agreement.

## Data and licences

All cases come from published open benchmarks, not from real patient records: AgentClinic (MIT), MedQA USMLE (CC-BY-4.0), MedCalc-Bench (CC-BY-SA-4.0), HealthBench (MIT), PhysicianBench (Apache-2.0) and EpiGraph (Apache-2.0). Material derived from MedCalc-Bench keeps its CC-BY-SA-4.0 licence.
