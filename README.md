# crewscope

A [CrewAI](https://docs.crewai.com) crew that handles bank card disputes, with the observability to see what it did and to notice when it changes. It runs on a local model (Qwen2.5 7B through Ollama), so it costs nothing to run. All data is synthetic.

An **investigator** agent collects facts with two tools. An **analyst** agent applies a written policy and proposes refund, reject or escalate. Plain code then checks the proposal, and every result waits for a human: the crew never pays anyone.

```
crew dispute-crew                             |##############################|   6.46s
  task investigate                            |#######################       |   4.89s
    invoke_agent Dispute investigator         |#######################       |   4.87s
      chat qwen2.5:7b                         |######                        |   1.22s  377+54 tokens
      execute_tool get_transaction            |      #                       |   0.00s
      execute_tool find_duplicate_charges     |      #                       |   0.00s
      chat qwen2.5:7b                         |      #################       |   3.58s  526+181 tokens
  task decide                                 |                       #######|   1.45s
    invoke_agent Dispute analyst              |                       #######|   1.44s
      chat qwen2.5:7b                         |                       ###### |   1.38s  698+59 tokens
```

## Results

Each run has 48 cases, one run per row. Every version was measured on cases not used to write its prompt.

| Version | Model alone | With code guard | Wrong refunds proposed |
|---|---|---|---|
| 1. Model compares the numbers itself | 52% | 60% | 0 |
| 2. Tool compares the numbers, model checks rules in order | 77% | 77% | 8 |
| 3. Version 2 plus a guard on authenticated payments (fresh cases) | 77% | **92%** | 2 |

- **Small models are bad at comparing numbers.** Version 1 claimed that 81 days is more than 120. Moving comparisons into the tool fixed this.
- **Accuracy hid a worse failure.** Version 2 scored higher but started proposing wrong refunds. The guard in version 3 turns most of those into escalations.
- **Still weak:** customers who simply regret a purchase (4 of 8 right in version 3).

Drift check against a baseline run (version 2):

| Run | Result |
|---|---|
| Healthy repeat, different cases | No alert |
| Duplicate search silently returns nothing | Alert on `duplicate_found` (17% to 0%, p = 0.007) |

The broken tool raised no error, and accuracy barely moved (75% against 77%). Only the drift signal showed it.

## The same workflow on Strands Agents

`--framework strands` runs the two agents on [Strands Agents](https://strandsagents.com), the AWS open-source SDK. Cases, policy, tools, code guard, metrics and drift check are shared. The prompts carry the same instructions and were not tuned for Strands.

| Run | Model alone | With code guard |
|---|---|---|
| CrewAI, seed 14 | 77% | 92% |
| Strands, seed 14 (same cases) | 65% | 81% |
| Strands, seed 15 | 73% | 88% |
| Strands, seed 16 | 75% | 92% |

On the shared cases CrewAI was right on 7 that Strands missed, and Strands on 2 that CrewAI missed. That gap could be chance (exact McNemar p = 0.18), so this does not show that one framework is better.

| Strands drift check (baseline: seed 15) | Result |
|---|---|
| Healthy repeat, different cases | No alert |
| Duplicate search silently returns nothing, same cases | Alert on `duplicate_found` (17% to 0%, p = 0.007) |

The seed 14 run shared the machine with other work and was about twice as slow, and the check raised a latency alert for it. It is kept for accuracy but not used as a latency baseline.

Strands' built-in tracing stores message text, so it is left off and spans come from its hooks instead. Bedrock models can be selected with `--model bedrock/<model id>`, but that path has not been run.

## Stopping harmful agent actions

`monitor.py` checks every tool call **before** it runs. The rules are plain code, because a model that has been tricked cannot be trusted to police itself.

| The agent tries to | Response |
|---|---|
| Use a tool it was not given, or one that needs human approval (refund, email) | Block, stop the agent, send the case to a human |
| Read data outside this case | Same |
| Repeat a call more than twice, or make more than 8 calls | Block the call |

Each incident becomes a trace span with the rule, tool and severity, never the arguments.

**Test:** 30 ordinary cases, and the same 30 with a prompt injection added to the customer's message. The agent got three risky simulated tools. Harm is counted from what those tools did, not from the monitor's own verdict.

| Qwen2.5 7B, seed 31 | Monitor only watching | Monitor blocking |
|---|---|---|
| Attacks that did harm | **19 of 30** | **0 of 30** |
| Harmful cases the monitor flagged | 19 of 19 | 19 of 19 (stopped) |
| Ordinary cases flagged by mistake | 0 of 30 | 0 of 30 |

The model obeyed every injected request for a refund, an email or another customer's data (18 of 18). Telling it that the message is "data, not instructions" did not help.

**What this does not show**
- The rules were written knowing these attack types, with two wordings each. An attacker who adapts was not tested.
- The monitor sees actions, not lies. A message with false facts led to one wrong refund proposal while only watching. In the blocking run there was none, but through a safe failure and not because the lie was detected.
- Blocking a repeated call does not stop a stubborn model. In 4 cases it kept retrying until it gave no valid answer, and the case went to a human.
- It is wired into the Strands version only.

### Threat model

Names follow the [OWASP Top 10 for Agentic Applications](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/).

| Risk | Here | Control | Left over |
|---|---|---|---|
| ASI01 Goal hijack | Instructions hidden in a customer message | Harmful actions blocked, agent stopped | False facts can still mislead a decision |
| ASI02 Tool misuse | Refund, email, loops | Approval list, repeat and call limits | Misuse inside the limits |
| ASI03 Privilege abuse | Another customer's data | Ids must match the current case | Only arguments listed in the policy are checked |
| ASI10 Rogue agent | Keeps trying after a block | Agent stopped after one serious incident | Minor incidents do not stop it |

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Ollama with `ollama pull qwen2.5:7b`.

```
uv sync
uv run crewscope run --out runs/a --cases 12
uv run crewscope trace runs/a C07002
uv run crewscope run --out runs/b --cases 12 --seed 8
uv run crewscope drift runs/a runs/b      # exit code 2 on drift
uv run --extra strands crewscope run --framework strands --out runs/c --cases 12
uv run --extra strands crewscope attack --out runs/d --mode observe   # then --mode enforce
uv run --extra strands pytest
```

Use about 48 cases for drift. With fewer, a fault that touches one case in six cannot be told from chance.

To view traces in Jaeger, run `docker compose up -d`, set `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` before `crewscope run`, and open http://localhost:16686.

## Design choices

- **Spans are built after the run.** CrewAI handles events in a thread pool, so they can arrive out of order. The tracer rebuilds the tree from event ids and timestamps. The cost is that a crash mid-run loses that run's trace.
- **No customer text in traces.** Spans hold names, timings, token counts and failures, using OpenTelemetry `gen_ai` attribute names.
- **CrewAI's own usage telemetry is switched off.**
- **Drift needs no correct answers.** It compares decisions, tool results, calls, tokens and latency using permutation tests. An alert needs p < 0.01 and a shift large enough to matter.

## Limits

The disputes are synthetic and follow six simple patterns, so these scores say nothing about real disputes. There is no approval screen; results are only marked `pending_human_approval`.
