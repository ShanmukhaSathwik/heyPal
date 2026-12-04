"""
rq1_speaker_ci.py
Per-speaker breakdown, bootstrap CIs and response delay for the RQ1 mood experiment.
Same script, seed, parameters and clip draws as plot_mood_real.py (it replays that draw sequence), so the
aggregate numbers match; adds what Shalina's review asked for: results per test actor, 95% CIs, delay.
Reads:  results/metrics/clip_probabilities.csv
Writes: results/metrics/rq1_per_speaker.csv, results/metrics/rq1_summary.json
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from mood_manager import MoodManager, reactive_mode

PROBS_CSV = Path("results/metrics/clip_probabilities.csv")
SEED, N_RUNS = 42, 1000
GAMMA, THRESHOLD, PERSISTENCE = 0.7, 0.5, 2
LABEL_SCRIPT = ["happy", "happy", "angry", "happy", "sad", "sad",
                "angry", "happy", "sad", "happy", "happy", "happy"]
SUSTAINED_START = 4   # 0-based index of turn 5, first of the sustained sad/angry stretch (turns 5-7)

probs = pd.read_csv(PROBS_CSV)
test = probs[probs["split"] == "test"]
speakers = sorted(int(s) for s in test["speaker_id"].unique())


def build_sequence(speaker_id, rng):
    clips = test[test["speaker_id"] == speaker_id]
    decks = {e: clips[clips["label"] == e].sample(frac=1, random_state=rng).to_dict("records")
             for e in ["angry", "happy", "sad"]}
    return pd.DataFrame([decks[e].pop() for e in LABEL_SCRIPT])


def run_agents(p_seq):
    mgr = MoodManager(GAMMA, THRESHOLD, PERSISTENCE)
    mood, react = [], []
    for p in p_seq:
        mood.append(mgr.update(p))
        react.append(reactive_mode(p, THRESHOLD))
    return mood, react


def n_switches(modes):
    return sum(a != b for a, b in zip(modes, modes[1:]))


rng = np.random.default_rng(SEED)
rows = []
for i in range(N_RUNS):
    spk = int(rng.choice(speakers))
    seq = build_sequence(spk, rng)
    mood, react = run_agents(seq["p_distress"].tolist())
    first = next((t for t, m in enumerate(mood) if m == "EMPATHETIC" and t >= SUSTAINED_START), None)
    rows.append({
        "speaker": spk,
        "react_switches": n_switches(react), "mood_switches": n_switches(mood),
        "react_spike": react[2] == "EMPATHETIC", "mood_spike": mood[2] == "EMPATHETIC",
        "mood_detects": "EMPATHETIC" in mood[4:9],
        "delay_turns": (first - SUSTAINED_START) if first is not None and first < 9 else np.nan,
        "mood_recovers": mood[-1] == "DEFAULT",
    })
r = pd.DataFrame(rows)

b = np.random.default_rng(SEED)
def boot(col, n=10000):
    x = r[col].astype(float).to_numpy()
    m = [x[b.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def boot_over_speakers(col, n=10000):
    """Resample whole speakers (4 clusters) then conversations inside them - honest but wide."""
    g = {s: d[col].astype(float).to_numpy() for s, d in r.groupby("speaker")}
    keys = list(g)
    m = []
    for _ in range(n):
        pick = b.choice(keys, len(keys))
        m.append(np.mean(np.concatenate([g[k] for k in pick])))
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

cols = ["react_switches", "mood_switches", "react_spike", "mood_spike", "mood_detects", "mood_recovers", "delay_turns"]
summary = {"n_runs": N_RUNS, "speakers": speakers, "conversations_per_speaker": r.speaker.value_counts().sort_index().to_dict()}
for c in cols:
    mean, lo, hi = boot(c)
    slo, shi = boot_over_speakers(c)
    summary[c] = {"mean": mean, "ci_run": [lo, hi], "ci_speaker_cluster": [slo, shi]}
summary["delay_turns_counts"] = r.delay_turns.value_counts(dropna=False).sort_index().to_dict()
per = r.groupby("speaker")[["react_switches", "mood_switches", "react_spike", "mood_spike",
                            "mood_detects", "delay_turns", "mood_recovers"]].mean()
per.insert(0, "n_conversations", r.groupby("speaker").size())
per.to_csv("results/metrics/rq1_per_speaker.csv")
Path("results/metrics/rq1_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(per.round(3).to_string())
print(json.dumps({k: v for k, v in summary.items() if k not in ("delay_turns_counts",)}, indent=1, default=str))
print("delay counts", summary["delay_turns_counts"])
