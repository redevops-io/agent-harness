"""G1 run 3 post-mortem numbers. READ-ONLY: it reads a finished run directory and writes one JSON file; it starts no rollout, calls no model and
changes nothing under the run directory.

    python -I analyze.py RUN_OUT_DIR numbers.json

Every figure in G1_RUN3_POSTMORTEM.md that is marked "verified" comes from here. Definitions (all from the run's own files):
  * a rollout is one task x one repeat inside an evaluation; it may hold up to two ATTEMPTS (trajectory.jsonl, trajectory_attempt2.jsonl);
  * "repeat turn": an assistant turn whose every tool call (name + arguments) was already made earlier in the same attempt;
  * "loop streak": consecutive assistant turns making exactly the same tool calls.
"""
import collections
import glob
import hashlib
import json
import os
import random
import statistics as st
import sys

RUN, OUT = sys.argv[1], sys.argv[2]
EVALS = {"0001": "seed (empty harness)", "0002": "R1 P1 final-verdict prompt", "0003": "R1 P2 data-scrutiny prompt",
         "0004": "R2 P1 time-boxed prompt", "0005": "R2 P2 discrepancy-hunt prompt"}   # mapping checked against rounds/*.outcome.json seconds


def h(calls):
    return tuple(hashlib.md5((n + a).encode()).hexdigest() for n, a in calls)


def attempt_stats(fn):
    rows = [json.loads(l) for l in open(fn)]
    a = [x for x in rows if x["kind"] == "assistant"]
    seen, out_seen = {}, {}
    n = rep = rep_same_out = pt = pt_rep = 0
    prev, streak, best, bstart, cstart, first_compact = None, 0, 0, None, None, None
    i = 0
    while i < len(rows):
        x = rows[i]
        if x["kind"] == "compact" and first_compact is None:
            first_compact = max([y["turn"] for y in rows[:i] if y["kind"] == "assistant"] or [0])
        if x["kind"] != "assistant":
            i += 1
            continue
        j = i + 1
        outs = []
        while j < len(rows) and rows[j]["kind"] == "tool":
            outs.append(rows[j].get("out", ""))
            j += 1
        pt += x["usage"]["prompt_tokens"]
        calls = x.get("tool_calls") or []
        if calls:
            n += 1
            k, ok = h(calls), hashlib.md5("".join(outs).encode()).hexdigest()
            if k in seen:
                rep += 1
                pt_rep += x["usage"]["prompt_tokens"]
                rep_same_out += ok in seen[k]
            seen.setdefault(k, set()).add(ok)
            if k == prev:
                streak += 1
                if streak == 1:
                    cstart = x["turn"] - 1
                if streak > best:
                    best, bstart = streak, cstart
            else:
                streak = 0
            prev = k
        i = j
    return dict(turns=len(a), tool_turns=n, repeat_turns=rep, repeat_same_output=rep_same_out, prompt=pt, prompt_on_repeat=pt_rep,
                completion=sum(x["usage"]["completion_tokens"] for x in a), longest_streak=best, streak_start=bstart, first_compact_turn=first_compact)


rollouts, attempts = [], []
for d in sorted(glob.glob(f"{RUN}/rollouts/eval-*")):
    ev = os.path.basename(d)[5:9]
    e = json.load(open(f"{d}/evaluation.json"))
    for r in e["rollouts"]:
        rd = f"{d}/{r['task'].replace('/', '__')}__r{r['rollout']}"
        s = json.load(open(rd + "/summary.json"))
        trs = sorted(glob.glob(rd + "/trajectory*.jsonl"))
        ats = [attempt_stats(f) for f in trs]
        for f, a in zip(trs, ats):
            a.update(ev=ev, task=r["task"], rollout=r["rollout"], file=os.path.basename(f))
            end = [json.loads(l) for l in open(f) if '"kind": "end"' in l][-1]
            a.update(stop=end["stop"], seconds=float(end["seconds"]))
            attempts.append(a)
        rollouts.append(dict(ev=ev, task=r["task"], rollout=r["rollout"], score=r["score"], stop=s["stop"], turns=s["turns"], n_attempts=len(ats),
                             reported_prompt=r["usage"]["actor_prompt_tokens"], all_attempts_prompt=sum(a["prompt"] for a in ats),
                             last_attempt_prompt=ats[-1]["prompt"], failure_class=(s.get("failure") or {}).get("class")))

R = {}
tot_rep = sum(r["reported_prompt"] for r in rollouts)
tot_all = sum(r["all_attempts_prompt"] for r in rollouts)
multi = [r for r in rollouts if r["n_attempts"] > 1]
R["token_accounting"] = dict(
    reported_actor_prompt=tot_rep, all_attempts_actor_prompt=tot_all, unreported=tot_all - tot_rep, rollouts=len(rollouts), rollouts_with_two_attempts=len(multi),
    reported_equals_last_attempt_only=sum(abs(r["reported_prompt"] - r["last_attempt_prompt"]) < 5 for r in multi),
    reported_equals_all_attempts_among_two_attempt=sum(abs(r["reported_prompt"] - r["all_attempts_prompt"]) < 5 for r in multi),
    single_attempt_reported_equals_trajectory=sum(abs(r["reported_prompt"] - r["all_attempts_prompt"]) < 5 for r in rollouts if r["n_attempts"] == 1),
    single_attempt_rollouts=sum(r["n_attempts"] == 1 for r in rollouts))

by = collections.defaultdict(list)
for r in rollouts:
    by[r["stop"]].append(r)
R["by_final_stop"] = {k: dict(n=len(v), reported_prompt=sum(x["reported_prompt"] for x in v), share=sum(x["reported_prompt"] for x in v) / tot_rep,
                              mean_turns=st.mean(x["turns"] for x in v), mean_score=st.mean(x["score"] for x in v)) for k, v in by.items()}
long_ = [r for r in rollouts if r["turns"] >= 100]
R["rollouts_100_plus_turns"] = dict(n=len(long_), share_of_reported_prompt=sum(x["reported_prompt"] for x in long_) / tot_rep,
                                    mean_score=st.mean(x["score"] for x in long_), mean_score_rest=st.mean(x["score"] for x in rollouts if x["turns"] < 100))

tt = sum(a["tool_turns"] for a in attempts)
rp = sum(a["repeat_turns"] for a in attempts)
R["repeats"] = dict(attempts=len(attempts), tool_turns=tt, repeat_turns=rp, repeat_share=rp / tt, repeat_with_identical_output=sum(a["repeat_same_output"] for a in attempts),
                    prompt_on_repeat_turns=sum(a["prompt_on_repeat"] for a in attempts), prompt_all=sum(a["prompt"] for a in attempts),
                    attempts_streak_ge20=sum(a["longest_streak"] >= 20 for a in attempts), attempts_streak_ge50=sum(a["longest_streak"] >= 50 for a in attempts),
                    longest_streak=max(a["longest_streak"] for a in attempts))
big = [a for a in attempts if a["longest_streak"] >= 50]
R["repeats"]["streak50_start_before_first_compaction"] = sum(a["first_compact_turn"] is not None and a["streak_start"] < a["first_compact_turn"] for a in big)
R["repeats"]["streak50_start_after_first_compaction"] = sum(a["first_compact_turn"] is not None and a["streak_start"] >= a["first_compact_turn"] for a in big)
R["repeats"]["streak50_streak_start_turns"] = sorted(a["streak_start"] for a in big)
R["attempt_stops"] = dict(collections.Counter(f"{a['stop']}|secs>={2100 if a['seconds'] >= 2099.9 else 0}|turns200={a['turns'] >= 200}" for a in attempts))

per_eval = {}
for ev, name in EVALS.items():
    v = [r for r in rollouts if r["ev"] == ev]
    at = [a for a in attempts if a["ev"] == ev]
    tm = collections.defaultdict(list)
    for r in v:
        tm[r["task"]].append(r["score"])
    per_eval[ev] = dict(name=name, mean_score=st.mean(r["score"] for r in v), task_means={k: st.mean(s) for k, s in tm.items()},
                        tasks_at_or_above_0_5=sum(st.mean(s) >= 0.5 for s in tm.values()), rollouts_at_or_above_0_5=sum(r["score"] >= 0.5 for r in v),
                        rollouts_200_turns=sum(r["turns"] >= 200 for r in v), rollouts_max_seconds=sum(r["stop"] == "max_seconds" for r in v),
                        rollouts_two_attempts=sum(r["n_attempts"] > 1 for r in v), repeat_share=sum(a["repeat_turns"] for a in at) / sum(a["tool_turns"] for a in at),
                        reported_actor_prompt=sum(r["reported_prompt"] for r in v), all_attempts_actor_prompt=sum(r["all_attempts_prompt"] for r in v))
R["per_eval"] = per_eval

random.seed(0)
seed = per_eval["0001"]["task_means"]
R["paired_vs_seed"] = {}
for ev in ("0002", "0003", "0004", "0005"):
    c = per_eval[ev]["task_means"]
    diffs = [c[t] - seed[t] for t in seed]
    bs = sorted(st.mean(random.choices(diffs, k=len(diffs))) for _ in range(10000))
    R["paired_vs_seed"][ev] = dict(mean_diff=st.mean(diffs), tasks_up=sum(d > 0 for d in diffs), tasks_down=sum(d < 0 for d in diffs), tasks_equal=sum(d == 0 for d in diffs),
                                   bootstrap_over_tasks_95=[bs[250], bs[9750]], note="8 tasks, one seed evaluation, four comparisons, no multiplicity correction: descriptive only")
pairs = collections.defaultdict(list)
for r in rollouts:
    pairs[(r["ev"], r["task"])].append(r["score"])
dd = [abs(v[0] - v[1]) for v in pairs.values()]
R["same_harness_same_task_two_rollouts"] = dict(pairs=len(dd), mean_abs_difference=st.mean(dd), max=max(dd), pairs_differing_by_0_2_or_more=sum(x >= 0.2 for x in dd))
R["max_rollout_score_per_task_over_all_evals"] = {t: max(r["score"] for r in rollouts if r["task"] == t) for t in sorted({r["task"] for r in rollouts})}
# were the candidate prompts delivered and followed? (the final chat message of every attempt that ended "done")
import re
follow = {}
for ev in EVALS:
    fin = 0
    heading = 0
    for f in sorted(glob.glob(f"{RUN}/rollouts/eval-{ev}-*/*/trajectory*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        if [x for x in rows if x["kind"] == "end"][-1]["stop"] != "done":
            continue
        last = [x for x in rows if x["kind"] == "assistant"][-1]["content"] or ""
        fin += 1
        heading += bool(re.search(r"##\s*(final )?(verdict|conclusion)", last, re.I))
    follow[ev] = dict(finished_attempts=fin, final_message_has_verdict_or_conclusion_heading=heading)
R["prompt_followed"] = follow
json.dump(R, open(OUT, "w"), indent=1, sort_keys=True)
print("wrote", OUT)
