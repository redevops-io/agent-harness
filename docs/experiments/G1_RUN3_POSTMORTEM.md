# G1 run 3 post-mortem (read-only)

Status of G1 run 3: **accepted as the final result against the pre-registered gate** ([G1_RUN3_RESULT.md](G1_RUN3_RESULT.md): complete, 2 of 6 distinct problems, 0 promotions, gate not met). This post-mortem does not reinterpret that result, rerun anything, change a threshold or a task, or redefine success. It reads the run's own files and the code at agent-harness `1c98946d` that produced them. No rollout was started, no model was called, and nothing under the run directory was changed.

Method and reproduction: [g1_run3_postmortem/analyze.py](g1_run3_postmortem/analyze.py) reads the run directory and writes [numbers.json](g1_run3_postmortem/numbers.json). Run files: `~/qualification/jobbench/g1-run3/out/` (`results.json`, `g1/sim.json`, `g1/rounds/*`, `g1/selector_replies.json`, `g1/proposer_replies.json`, `rollouts/eval-*/…`).

**Convention.** *Verified* = read directly from a run file or from the code, or recomputed from them by `analyze.py`. *Hypothesis* = an explanation consistent with the data that the data cannot establish; the test that would settle it is named. Proposed improvements are not in this file; they are in [G1_FUTURE_WORK.md](G1_FUTURE_WORK.md).

## 0. What was run (verified)

Five evaluations of 16 rollouts each (8 tasks × 2): the empty seed harness (four zero-byte files), then four candidate system prompts. The harness text reaches the actor as `extra_system` (`sim/bench_eval.py:83`); the judge reads only the delivered files (`bench/evalkit.py`, `judge_output`: fingerprint of the delivered files, the rubrics and the judge identity). Settings: 200 turns, 2100 s wall clock per attempt, context compaction on, `supervise=false`, up to 2 attempts per rollout, `pass_score` 0.5.

| eval | harness | mean rollout score | tasks with mean ≥ 0.5 | rollouts ≥ 0.5 | rollouts ending at 200 turns / wall clock | rollouts needing a 2nd attempt |
|---|---|---|---|---|---|---|
| 0001 | seed (empty) | 0.103 | 0 | 0 | 3 / 4 | 1 |
| 0002 | R1 P1: final-verdict prompt | 0.144 | 0 | 0 | 8 / 1 | 9 |
| 0003 | R1 P2: data-scrutiny prompt | 0.178 | 0 | 0 | 4 / 4 | 5 |
| 0004 | R2 P1: time-boxed prompt | 0.224 | 0 | 2 | 2 / 4 | 2 |
| 0005 | R2 P2: discrepancy-hunt prompt | 0.150 | 0 | 0 | 5 / 2 | 5 |

## 1. Why every evaluation scored 0.0

**Verified.**

1. The evaluation score is the fraction of tasks whose mean rubric score over their rollouts is at least `pass_score` = 0.5 (`sim/bench_eval.py:208`). It is not the mean rubric score. The mean rubric score is recorded separately (`mean_score`) and was 0.103 to 0.224.
2. No task reached a mean of 0.5 in any of the 40 task-evaluations. The best task mean was 0.48 (social_science_research_assistants/task3, evaluation 0004: rollouts 0.32 and 0.64). Two of 80 rollouts reached 0.5 (0.64 and 0.58, both in evaluation 0004); the other 78 did not.
3. The zeros are not judge failures: 541 judge requests, 0 failed, and the oversize deliverable that stopped run 2 was judged.
4. Two causes of low rollout scores are visible in the files:
   - **No deliverable.** 12 of the 80 final rollouts ended with no deliverable and score 0 by rule (`no_output`). 37 of 80 rollouts ended on the turn or wall-clock limit (mean score 0.108 at 200 turns, 0.140 at the wall clock, against 0.193 for rollouts that finished on their own).
   - **Delivered but wrong on the rubric's specific findings.** civil_engineers/task3 scored 0.00 in all 10 rollouts, most of them delivered and valid. The judge's reasoning in the sample read (`judge/civil_engineers__task3__r1.json`) is that the deliverable "corrected" the CSV in the opposite direction from the rubric (it replaced the out-to-out deck area by the clear roadway area). That is a capability result on the task, not an infrastructure one.
5. The pass bar was never approached: 78 of 80 rollouts were below it, and the typical rollout sat at 0.1 to 0.2.

**Hypothesis.** H6: a 0.5 task-mean bar is too far above what this actor reaches on this task set (best task mean 0.48) for the pass fraction to carry any signal at this scale. This is an observation about the pre-registered metric, not a proposal to change it for G1.

## 2. The two distinct problems and their disposition

**Verified** (`g1/sim.json`, `g1/rounds/*.outcome.json`). Both were opened in round 1 by the proposer's own labels; no further problem was opened in rounds 2–4.

| id | text (the proposer's) | attempts | disposition |
|---|---|---|---|
| P1 | "The model fails to produce a final verdict or structured deliverable, often due to hitting turn limits while exploring or failing to format the final output correctly for the evaluator." | 2 evaluated (R1, R2); 2 proposed and screened out (R3, R4) | not accepted; 0 fixed, 8 missed each time |
| P2 | "The model fails to identify specific data discrepancies and calculations required by the tasks, often missing key details in the source documents." | 2 evaluated (R1, R2); 2 proposed and screened out (R3, R4) | not accepted; 0 fixed, 8 missed each time |

Observations that bear on how to read "2 distinct problems" (verified):

- The gate counts problem labels in memory; it does not count independent failure causes. Both labels came from one feedback screen of the same seed failures in round 1.
- P1's premise rests on a sentence the harness generated, not on something the actor did. For a task whose evaluator extracted no verdict, `describe_failure` v2 (`sim/llm.py:75-84`) appends "EVALUATOR: graded incorrect because NO VERDICT was given in the reply." JobBench tasks have no extracted verdict (`observed` is empty for all 8 tasks in every evaluation), so every failing task carried that sentence. The proposer's rationale quotes it in all four P1 proposals ("The evaluator specifically flags 'NO VERDICT' as the reason for failure"). The formatter was written for the earlier ALLOW/DENY policy task.
- The instruction P1 produced (end the chat reply with a "VERDICT" section) cannot reach the score: the judge reads files, not the reply. The prompts were nevertheless delivered and followed (final message has a verdict/conclusion heading: 0 of 9 finished attempts for the seed; 6 of 7, 4 of 8, 6 of 10, 8 of 9 for the four candidates), so the evaluations did test the interventions as written; they tested an intervention aimed at a surface the judge does not score.

## 3. All proposed candidates, rejection reasons and evidence

Eight proposals, all edits to `systemprompt.md` (the only editable file: `experiment_jobbench.py:82`), 1.0 to 2.1 kB each; every proposal predicted all 8 tasks would be fixed.

| round | id | direction | evaluated? | mean score (seed 0.103) | pass fraction | outcome and recorded reason |
|---|---|---|---|---|---|---|
| 1 | P1 | require a "Final Verdict" section, stop exploring | yes (eval 0002) | 0.144 | 0/8 | selector chose none: "Both candidates have a score of 0.000 with no newly passing or failing tasks, indicating no measured improvement over the current harness." |
| 1 | P2 | scrutinise documents, list discrepancies, show calculations | yes (0003) | 0.178 | 0/8 | same selector decision |
| 2 | P1 | "time-boxed execution" protocol, VERDICT section at the end | yes (0004) | 0.224 | 0/8 | selector chose none: "…score of 0.000 with no newly passing tasks, and the previous attempts for both root causes (P1 and P2) also failed to improve performance, indicating that these prompt-level interventions are not effective…" |
| 2 | P2 | "discrepancy hunt" checklist | yes (0005) | 0.150 | 0/8 | same selector decision |
| 3 | P1 | "deliverable-first" protocol, VERDICT section | no | – | – | screened out (`[false, false]`); the screen records booleans only, no reason |
| 3 | P2 | discrepancy checklist, second wording | no | – | – | screened out |
| 4 | P1 | "verdict-first" structure | no | – | – | screened out (`[false, false]`) |
| 4 | P2 | systematic discrepancy check | no | – | – | screened out |

Verified from the code: the screening rule given to the selector is to drop a proposal that "repeats a direction the memory shows was tested without new evidence, … is specific to single tasks …, or is needlessly complex" (`sim/llm.py`, `LLMSelector.screen`). The four screened-out proposals are rewordings of the round-2 ones (compare the `what` fields in `rounds/round-00{2,3,4}.manifest.json`). **Hypothesis:** that rule is why they were dropped; the screen reply is a bare list of booleans, so the stated reason is not in the run record.

Rounds 3 and 4 therefore ran no evaluation at all (the current harness's cached seed result was reused). The 5 evaluations are the seed plus the four round 1–2 candidates.

## 4. Where the bottleneck was

Stage by stage, with the evidence.

**Discovery (verified: saturated after round 1).** The harness never changed, so the proposer was shown the same seed failures with the same wording in every round (`current.mean_score` is 0.103416 in all four rounds). Only the memory and the history differed. Round 1 opened two problems; rounds 2–4 reused P1 and P2. Nothing new entered the loop after round 1. The failure text the proposer saw includes the stop reason and turn count (its round-2 rationale cites "200 turns"), but not the repeated-call evidence in §5.

**Candidate generation (verified: narrow).** One editable file, two directions, four wordings each; no proposal touched anything but prompt text, and all predicted all 8 tasks. The dominant failure mechanism in §5 is in the tool-use loop; a system prompt can ask the actor not to loop (all four did) but cannot detect or stop it.

**Verification (verified: signal at noise level).** 16 rollouts per candidate, 2 per task. For the same harness and task, two rollouts differ by 0.127 on average (maximum 0.458; 16 of 40 pairs differ by 0.2 or more). The candidate-minus-seed differences in mean score were +0.041, +0.074, +0.121 and +0.047, which is the size of that spread. Per-task bootstrap 95% intervals for the differences are [−0.04, +0.12], [−0.00, +0.15], [+0.03, +0.24], [−0.04, +0.13]. These are descriptive: one seed evaluation, four comparisons, no multiplicity correction, 8 tasks.

**Acceptance (verified: blind to the graded signal).** The selector is shown, per candidate, `score` (the pass fraction), newly passing and newly failing tasks, predicted fixes and edit size (`LLMSelector.choose`), not the mean rubric score. With 0.000 against 0.000 and no task flipping, "none" was the answer the information supported, and both selector replies say so. The loop does have a tie-break on mean score, but it runs only after the selector has chosen a candidate (`sim/loop.py`, `step`), so it never ran.

**Conclusion.** The binding constraint was verification and acceptance: with the pass fraction identically 0.0 before and after, no candidate could be distinguished from the seed by the signal the selector saw, however it behaved. The discovery and generation stages were also thin (one failure view, one editable file, a partly misleading failure sentence), so more graded information at acceptance would have exposed that, not removed it. Which of these would have changed the outcome is not something this run can show (H5 below).

## 5. Why actor token use was so high, and what was redundant

**Verified.**

1. **The reported actor total undercounts.** `results.json` reports 254,840,490 actor prompt tokens. The trajectories hold 408,287,490 (`numbers.json`, `token_accounting`). The difference, 153,447,000 (60% of the reported figure), is the first attempt of the 22 rollouts that were retried: the reported per-rollout usage equals the last attempt only in 22 of 22 retried rollouts, and equals the trajectory total in 58 of 58 single-attempt rollouts. The judge figures (10.5 M prompt, 2.2 M completion over 541 requests) and the engineer figures are unaffected. G1_RUN3_RESULT.md carries a measurement note.
2. **Cost is proportional to turns.** Compaction holds the window near 46 k tokens (the compaction events in the attempts read record `estimated_before` of 45.9 k to 49 k), so in the 39 attempts that ran to 200 turns each turn after turn 25 sent 40 k tokens on average (per-attempt means 35 k to 54 k). Tokens therefore follow turns: the 22 rollouts that ended at 200 turns used 65% of the reported prompt tokens, and the 31 rollouts of 100 turns or more used 85%, while scoring lower than the rest (0.119 against 0.186).
3. **Most of those turns repeated themselves.** 7,453 of 11,111 tool-calling turns (67.1%) made calls identical to an earlier call in the same attempt, and 7,229 of those (97%) also got an identical output. They used 297 M of the 408 M prompt tokens (72.8%). 37 of 102 attempts contain a run of 50 or more consecutive identical calls (44 contain 20 or more; the longest is 186 turns). The runs begin early, at turn 12 to 62 (a typical one at turn 20), then continue to the 200-turn limit. In the example read in full, the actor ran the same script about 180 times and got the same line each time ("final calc 24818.72"), with no message text.
4. **The loops are not caused by compaction in most cases.** 28 of the 37 long runs started before the first compaction event; 9 started after.
5. **Retries start from nothing and mostly repeat the failure.** All 22 first attempts ended on a limit with no deliverable (17 turn limit, 5 wall clock). A second attempt starts in a fresh workspace with no knowledge of the first (`bench/jobbench.py`, the attempt loop). It produced a deliverable in 10 of 22; the other 12 rollouts scored 0 by rule. Final mean score of retried rollouts: 0.053, against 0.201 for rollouts that did not need a retry.
6. **The loop guard does not see repetition and the classifier cannot report it.** `LoopGuard` (`guardrails.py`) is a turn counter. `failure_class.classify` has an `identical_call_loop` class, but its `repeats` counter is initialised to 0 and never incremented (`failure_class.py:18,38`), and `supervise` was false, so the loops appear in the files as `turn_limit` or `invalid_deliverable`. `refused_or_repeated_calls` is 0 in every summary.

**Hypotheses.**

- H1: the round-2 time-boxed prompt reduced looping. Evaluation 0004 had the lowest repeat share (48.7%, against 68–72% for the others) and the fewest 200-turn rollouts (2), and the highest mean (0.224). One evaluation, confounded with sampling noise; settled only by replicating it.
- H2: the loops are an actor/tooling degeneration (same command, same output, empty message text) that a prompt does not address. The seed shows it too (3 rollouts at 200 turns, 4 at the wall clock). Settled by comparing the same actor with a repetition guard on and off.
- H3: compaction at the cap changes one item per turn, which would defeat prefix caching on the actor server and make each repeated 45 k window a full prefill. The usage records have no cached-token field and the actor server was not inspected, so the data cannot say whether any of the 408 M tokens were served from cache.

## 6. Was the self-learning mechanism meaningfully exercised?

**Verified: every component executed and passed information to the next.**

- The change manifest for each round was written before any candidate ran, and recorded all 8 proposals with their cited root causes and predictions.
- Rejected attempts were recorded (`record_rejected: true`): 4 attempts, 2 problems, record of 2,395 tokens.
- The memory fed back: the proposer received 121 characters in round 1, 4,944 in round 2, 9,577 in rounds 3 and 4. In round 2 the proposer attributed its proposals to the existing ids P1 and P2, and the selector's reason cites the P1 and P2 history. In rounds 3 and 4 the screen rejected all four proposals.
- Judge, evaluation, selection, memory write and resume machinery ran for 23.2 h with no judge failure.

**Verified: what was exercised had almost no content.**

- The memory recorded every attempt identically: `fixed: []`, `missed:` all 8 tasks, `passed: 0`. It holds no mean score, stop reason, token or repetition information, so it cannot tell the +0.12 attempt from the +0.04 one. It carries "was tried and did not pass", not the graded evidence.
- No promotion happened, so the harness never changed. The central claim of the mechanism, that a promoted change plus memory improves later rounds, was not tested at all. The gate measured memory accumulation (distinct problems), and by that measure it was exercised but did not reach six.

**What the data does not say.** It gives no evidence for or against self-learning. A run in which the acceptance signal is constant cannot test it.

## 7. Open hypotheses that could be settled later (none run)

| id | hypothesis | would be settled by |
|---|---|---|
| H1 | the time-boxed prompt reduced looping and raised the mean | replicating evaluation 0004 and the seed with more rollouts |
| H2 | the loop is actor/tooling degeneration, not prompt-addressable | the same actor with and without a repetition guard |
| H3 | compaction defeats the actor server's prefix cache | the server's cache hit counters for a replayed rollout |
| H4 | the "NO VERDICT" sentence caused P1 | the same round with the sentence not generated |
| H5 | part of the four gains is noise from a single seed evaluation | repeated seed evaluations |
| H6 | the 0.5 bar is unreachable for this actor on this task set | the distribution of task means over many seed evaluations |

## 8. Corrections to this repository's own record

- The actor token figure in G1_RUN3_RESULT.md is the reported one and is kept; a measurement note was added next to it with the 408.3 M trajectory total (§5.1). The gate outcome is unchanged.
- No claim in G1_RUN3_RESULT.md about the gate, the problems, the promotions or the size condition is affected by anything above.
