# Future work arising from the G1 run 3 post-mortem

This file proposes work. **None of it is a correction to G1, and none of it changes G1's result, gate, thresholds or tasks.** It does not authorise a rerun. Every item would start a new, separately pre-registered experiment or a separate harness change, and each needs an owner decision. Each item names the finding in [G1_RUN3_POSTMORTEM.md](G1_RUN3_POSTMORTEM.md) it answers.

## A. Measurement and recording (no experiment needed; harness changes)

1. **Count every attempt's actor usage.** Reported actor tokens covered the last attempt only (postmortem §5.1; 153 M of 408 M missing). Report per attempt and in total.
2. **Fix the repetition counter.** `failure_class.classify` never increments `repeats`, so `identical_call_loop` cannot be reported without a supervisor (§5.6). Count repeated identical tool calls from the trajectory.
3. **Describe failures by what happened.** The v2 formatter writes "NO VERDICT was given" for any task without an extracted verdict (§2). Describe graded tasks by their rubric result, stop reason, deliverable status and repetition counts, and never by a verdict that the task does not have.
4. **Make the memory carry graded evidence.** Record per attempt the mean score per task, the stop-reason mix and the repetition share, so attempts can be told apart (§6).
5. **Record the screen's reason.** The screen returns booleans only; store a one-line reason per proposal (§3).

## B. Acceptance (a new experiment would have to pre-register it)

6. **Show the selector the graded signal.** Give it the mean rubric score and per-task mean differences with their rollout spread, and let it prefer a candidate on a graded improvement that exceeds the measured noise (§4, §6). The loop already has a mean-score tie-break that runs after the choice; moving the information in front of the choice is the change.
7. **Size the evaluation to the noise.** Two rollouts per task give a within-task spread of about 0.13 (§4). Choose rollouts per task and repeated seed evaluations from that, and report the seed's own variance before comparing candidates (H5).
8. **Pre-register the pass bar against reachability.** State the achievable range from a seed evaluation before setting a bar that drives acceptance (§1, H6).

## C. What the harness can change

9. **Widen the edit surface to the loop.** The proposer could edit one prompt file. The failure that consumed 73% of the tokens is a repeated-call loop in the tool path (§5). A candidate that adds a repetition guard (refuse or break a call identical to the previous one, force a different action or a write) is a different kind of edit from a prompt and would need its own protocol.
10. **Make retries informed.** A second attempt starts from nothing (§5.5). Carry forward what the first attempt established (files read, the partial results written), or end the rollout early when its repetition share passes a threshold instead of running to 200 turns.
11. **Test H1 and H2 directly.** Replicate the time-boxed prompt against the seed, and run the same actor with and without a repetition guard, to separate "prompt reduces looping" from "the loop is not prompt-addressable".

## D. Cost

12. **Measure server-side cache use during actor rollouts** and check how compaction interacts with prefix caching (H3). If cache hits are low, hold compaction boundaries fixed for longer stretches so the prefix is stable.
13. **Stop no-progress rollouts.** A rollout whose last N turns are identical calls with identical output has no path to a deliverable (§5.3); ending it would have removed most of the 297 M tokens spent on repeat turns, with no change to any score that depended on a deliverable.
