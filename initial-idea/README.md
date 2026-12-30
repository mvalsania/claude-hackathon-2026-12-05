# Initial idea: a practice environment for clinical reasoning

Before Health Navigator, the team's first direction was a small reinforcement-learning style environment for clinical decision support, built only on openly licensed benchmark data.

## The idea

- An environment presents a patient case: age, sex and chief complaint.
- An agent (a Claude model) works the case up step by step. Each turn it can ask for history, an exam finding or a test, or commit to a diagnosis.
- The environment answers only from the recorded case, word for word, so nothing is invented.
- The reward is 1 for a correct final diagnosis (a model judge accepts synonyms), minus a small cost per test ordered, so careful workups score higher than both guessing early and ordering everything.
- A local viewer replays each episode as a conversation between the environment and the agent, with a running reward chart.

## Why it was interesting

It turns "is the model good at medicine?" into something measurable: the same cases, the same reward, different policies and models side by side. It also made the trade-off between accuracy and the cost of gathering information visible.

## Why it is only described here

The code and data samples were written by teammates and live in their repository, so they are not copied into this one. The underlying cases came from published open benchmarks (for example AgentClinic and MedQA), not from any real patient records.
