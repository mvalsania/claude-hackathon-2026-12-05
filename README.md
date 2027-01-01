# Claude hackathon, 5 December 2026

<img src="assets/event-cover.jpg" alt="Claude Community San Francisco: Claude Build Day" width="320">

*Event artwork by the organisers.*

What our team of three built in one day at **Claude Build Day** ([Claude Community x Release Before Ready](https://luma.com/clauderbr)), a Claude hackathon in San Francisco presented by 500 Global, on 5 December 2026. **The project was selected as a finalist**: attendees voted, and the most-voted projects demoed on stage.

Thirty minutes before the submission deadline, a teammate and I decided on a last-minute pivot: we set aside the idea we had built all day and submitted Health Navigator instead. Both are in this repository.

## What is here

| Path | What it is |
|---|---|
| [`demo/index.html`](demo/index.html) | **Health Navigator**, the concept we presented: a clickable prototype of a health benefits assistant that an employer could offer to its employees. |
| [`initial-idea/`](initial-idea/) | The idea we built first and pivoted away from: a practice environment for clinical reasoning, with its code, data samples and results. |

## Health Navigator

**Live demo:** https://mvalsania.github.io/claude-hackathon-2026-12-05/demo/

One self-contained HTML file. Step through with the arrow keys or the tabs.

The prototype walks through three moments in an employee's year:

1. **Plan selection.** A few questions (who is covered, ongoing conditions, prescriptions, doctors to keep), then the employer's plans compared on expected total yearly cost instead of premium alone.
2. **Benefits maxing.** The perks and balances that come with the plan (employer HSA money, FSA deadlines, discounts), which the employee can share with a personal AI agent so they come up at the moment of spending.
3. **Appeals.** A claim held up by a missing prior authorization form: the assistant explains the notice in plain English, prepares the email, the form and the letter, and sends nothing until the person confirms.

Design choices worth noting:

- **Human in the loop.** Every outbound action waits for an explicit confirmation, and the person can edit each draft first.
- **Minimal sharing.** Only plan information goes to the personal agent. Claims and medical history never do.
- **Agent to agent.** The assistant hands structured benefits to another agent, instead of expecting people to open one more portal.

## Scope and limits

- This is a front-end prototype made to tell a product story in a few minutes. It has no backend, makes no model calls at runtime and uses no real data.
- Every person, company, plan, price, identifier and document in it is fictional.
- Personal project, built outside of work. It is not affiliated with or endorsed by any employer, health plan, the event organisers or Anthropic, and it is not medical, legal or benefits advice.
