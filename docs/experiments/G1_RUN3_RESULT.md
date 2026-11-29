# G1 run 3 result (amendment 4, option A; one run, from the seed harness)

Harness agent-harness `1c98946d`; judge server `--max-model-len` 163,840 (qualified, `ctx160k/QUALIFICATION_RESULT_v3.md`); model qwen3.8-27b; 8 tasks, 4 rounds, 2 candidates, 2 rollouts, 3 workers; same arguments as run 2. Started 2026-11-28 ~13:45 EST, ended with exit status 0, status `complete`, 83,492 s (23.2 h). Files: `~/qualification/jobbench/g1-run3/out/` (results.json, g1/rounds, rollouts, run.log).

**Evaluation completed this time.** 5 evaluations, 80 rollouts, 541 judge requests, 0 failed judge requests; the oversize deliverable of run 2 was judged (evaluation 4) and nothing was truncated, retried into thinking-off, or regenerated.

**The gate is NOT met.** Distinct problems recorded: 2 (the gate needs >= 6); attempts 4; promotions 0; in every round "no candidate was accepted: the harness is unchanged". The memory-size condition holds (record 2,395 tokens; selected budget 1,197; the selected runner's absolute 3,000-token budget is not exceeded). The six-distinct-problem threshold, and the rule that a result against the gate is accepted whatever it is, were not touched. The comparison of complete against selected memory runs only if the gate passes, so it was not made.
evolve_scores per evaluation: 0.0, 0.0, 0.0, 0.0, 0.0 (pass_score 0.5).

**Token use (measured, API cost 0).** Actor 254,840,490 prompt + 3,502,098 completion; judge 10,454,776 prompt + 2,225,027 completion over 541 requests (all measured); engineer (proposal model) 10 calls, 46,274 prompt + 5,354 completion.

**Measurement note (added after the post-mortem; the figures above are kept as reported).** The reported actor prompt total counts, for each of the 22 rollouts that needed a second attempt, the last attempt only. The trajectories of all attempts hold 408,287,490 actor prompt tokens, 153,447,000 more than reported; the 58 single-attempt rollouts match exactly. Judge and engineer figures are unaffected, and nothing about the gate changes. See [G1_RUN3_POSTMORTEM.md](G1_RUN3_POSTMORTEM.md) (§5.1).

**What this does and does not show.** It is a valid, complete G1 result against the pre-registered gate: the harness did not accumulate six distinct problems under this configuration. It is not evidence about SIM beyond that, and no claim follows from it about the approach in general. Not done, on purpose: no rerun, no threshold or task change, no reading of individual verdicts into the gate. Whether and how to use the result is an owner decision.
