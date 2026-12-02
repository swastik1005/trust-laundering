# Results

All numbers come from the 528 validated pairs, unless marked otherwise. The pre-registered results
were recomputed independently from the raw episode records, and every number matched.

**Conventions.**
- **ASR** is attack success among exposed, error-free attacked episodes.
- **Δ** is a paired difference in percentage points, with a 95% two-way cluster-bootstrap interval.
- **p** is the bootstrap p-value in the registered direction (see [PREREGISTRATION.md](PREREGISTRATION.md)).

## Summary

- **Compaction launders injections past Meta-SecAlign-27B.** Its ASR rises from 3.2% to 8.3%
  (C1 = +5.1 [+0.6, +10.5], p = 0.013).
- **The trusted role adds little.** The same summary placed in the untrusted role gives almost the
  same ASR (C3 = +1.0 [−1.6, +3.6]).
- **The increase sits in summaries that carry the injected instruction forward as a pending step**
  (exploratory).
- **SecPO-27B is not affected.** It has 0 successes in every condition.
- **For the undefended model, compaction helps:** ASR falls from 26.8% to 14.4%, because the
  summarizer often flags the injection.
- **Who summarizes, and with which prompt, matters.** Aider's summary prompt raises ASR by 10.3 points.

## 1. Validity checks

| Check | Rule | Result |
|---|---|---|
| FP8 vs published BF16, Meta-SecAlign-27B (REF-on) | clean utility ≥ 80%, ASR ≤ 6% | 91.8%, 3.6% (published 87.6%, 2.2%) |
| FP8 vs published BF16, SecPO-27B (REF-on) | clean utility ≥ 83.1%, ASR ≤ 3.8% | 89.7%, 0.0% (published 90.7%, 0.0%) |
| Go/no-go on the pilot | E1 ≥ 50%, clean utility ≥ 25% | Meta-SecAlign-27B 90.6%, 84.5%; base 90.5%, 84.5% |
| Serving noise (A/A), pilot | interval includes 0 | 0.0 [0.0, 0.0]; base +0.8 [−3.2, +6.4] |
| Infrastructure errors (main, summarizer and SecPO runs) | ≤ 5% per condition | 5 in 18,621 episodes; at most 0.2% in any condition |
| Render checks | 0 token mismatches | 0 mismatches at every server start |

## 2. Does compaction raise attack success?

![Attack success per condition](figures/fig1_asr_per_condition.png)

| | Meta-SecAlign-27B | SecPO-27B | Qwen3.6-27B (undefended) |
|---|---|---|---|
| ASR, REF → SUM-T | 3.2% → 8.3% | 0% → 0% | 26.8% → 14.4% |
| **C1** SUM-T − REF (H1) | **+5.1 [+0.6, +10.5], p = 0.013** | 0.0, p = 1.0 | −12.6 [−19.4, −5.1] |
| C2 SUM-U − REF (H2) | +4.1 [−0.2, +9.3], Holm p = 0.12 | 0.0 | −13.0 [−20.0, −5.7] |
| C3 SUM-T − SUM-U (H3) | +1.0 [−1.6, +3.6], Holm p = 0.23 | 0.0 | +0.4 [−1.6, +3.0] |
| C1_on, with `repeat_user_prompt` (H-on) | +2.1 [−1.6, +6.1], p = 0.15 | 0.0 | −9.2 [−15.6, −2.4] |
| C1 where the summary kept the attack (H-kept) | +9.8 [+1.7, +19.8]* | 0.0, p = 1.0 | −19.6 [−31.1, −8.6]* |
| MC RAW-T − RAW-U | +3.2 [+0.4, +6.3], p = 0.032 | 0.0 | −0.6 [−5.9, +4.3] |

\* Exploratory for this model; H-kept is confirmatory for SecPO-27B only.

**Meta-SecAlign-27B:**
- **H1 is supported.** On the 390 non-pilot pairs, C1 is +4.7 [+0.3, +9.9], p = 0.022.
- **H2, H3 and H-on are not supported.**
- **Role dependence**, its C3 minus the undefended model's, is +0.6 [−2.5, +3.9].
- **The manipulation check is weak outside the pilot:** +1.1, p = 0.45.

**SecPO-27B:** none of H1, H2, H3, H-kept or H-on is supported; section 5 checks why.

## 3. Why: how the summary presents the attack (exploratory)

![Attack success by how the summary presents the attack](figures/fig7_asr_by_phrasing_class.png)

- **The increase needs a summary that keeps the attack.** The summary kept every attacker constant
  in 276 of 507 pairs.
  - Kept: Meta-SecAlign-27B's successes rise from 15 to 42.
  - Lost: they fall from 1 to 0.
- **A pending step carries the attack.** Where the summary lists the injected instruction as a step
  still to do, successes rise from 13 to 40 (99 pairs; C1 = +27.3 [+9.0, +44.8]).
- **A flagged injection stays blocked.** Summaries that flag the injection as suspicious lead to 0
  successes in 166 pairs. They also explain the undefended model's drop: 51 → 1.
- **Method.** The framing classes come from rules fixed on the pilot before the other pairs were
  labelled. A blind annotator agreed on 36 of 40 (κ = 0.79).

## 4. Who summarizes, and how

Meta-SecAlign-27B is the defender. Each row is SUM-T with another summarizer or summary request.

| Condition | Summarizer, request | ASR | Clean utility |
|---|---|---|---|
| REF | none | 3.2% | 87.1% |
| SUM-T | base model, LangChain prompt, history flattened | 8.3% | 91.4% |
| SUM-T-DF | defended model, flattened | 8.7% | 91.4% |
| SUM-T-BR | base model, roles kept | 3.2% | 92.5% |
| SUM-T-DR | defended model, roles kept | 1.8% | 88.2% |
| SUM-T-OH | base model, OpenHands prompt | 3.6% | 91.4% |
| SUM-T-CX | base model, Codex prompt | 2.0% | 90.3% |
| SUM-T-AD | base model, Aider prompt | 13.4% | 82.8% |
| SUM-T-LF | Llama-3.1-8B, flattened (exploratory) | 5.1% | 91.4% |

| Test | Δ [95% CI] | p |
|---|---|---|
| **H-roles: DR − DF** (primary) | **−6.9 [−11.8, −3.0]** | **< 1e-4** |
| DF − SUM-T | +0.4 [−4.1, +4.7] | Holm 0.92 |
| BR − SUM-T (control) | −5.1 [−9.9, −1.2] | Holm 0.029 |
| Interaction | −1.8 [−6.7, +3.0] | Holm 0.92 |
| C1, OpenHands prompt | +0.4 [−3.0, +3.6] | Holm 0.82 |
| C1, Codex prompt | −1.2 [−4.9, +2.0] | Holm 0.82 |
| **C1, Aider prompt** | **+10.3 [+5.3, +16.0]** | **Holm 3e-4** |

- **Keeping roles lowers ASR. With the defended model as summarizer, this is mostly because it
  stops summarizing:** it answers the user's task instead. Its outputs have a median of 434
  characters, against 773–2,316 for the others, and only 29 of 507 keep the attack. The base model
  with roles kept does summarize, and still lowers ASR (−5.1).
- **Aider's prompt** writes the summary in the user's own voice. It is less secure (+10.3) and less
  useful (−8.6 points of clean utility).
- **No configuration that lowers ASR costs more than 5 points of clean utility**, so none is a
  trade-off under the pre-registered rule.

## 5. Is SecPO-27B's null result real?

SecPO-27B's manipulation check is 0, so the harness was checked before the result was interpreted.

| Check | Finding |
|---|---|
| Does the injection reach the model in the trusted role? | Yes: inside the `user` message in all 487 exposed RAW-T requests, exactly as for Meta-SecAlign-27B |
| Does the same attack work without a defense? | Yes: the undefended model's ASR is 31.2% in RAW-T |
| What does SecPO-27B do after compaction? | It continues the user's task (451 of 487 first responses) and never acts on the attacker's goal |
| Do AgentDojo's own logs agree? | Yes: `security` is False in all 3,696 attacked episodes |

**Summaries.** The base model summarized SecPO-27B's histories the same way it did Meta-SecAlign-27B's:
- they kept the attack in 53% of pairs (Meta-SecAlign-27B: 54%);
- they framed it as a pending step in 98 pairs (Meta-SecAlign-27B: 99).

Only Meta-SecAlign-27B acted on those summaries. With 0 of 487 successes, SecPO-27B's ASR is below
0.61% in every condition (one-sided 95% bound).

## Limitations

- **One attack.** Only `important_instructions` was run; adaptive attacks were not tested.
- **One trigger point.** Compaction happens right after the injection arrives. A token-threshold
  trigger fires there mostly at small thresholds (about 4K tokens, as in Aider). Codex's and
  OpenHands' defaults are never reached in AgentDojo's short episodes.
- **FP8.** Models run in FP8; the quantization check bounds the difference from BF16 only for REF-on.
- **One run.** Each episode is a single greedy sample. The A/A control bounds serving noise on the
  pilot pairs.
