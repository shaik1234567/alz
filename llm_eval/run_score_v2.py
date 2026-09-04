"""
Final consolidated report: three configurations, scored with the same
scoring.py rubric used throughout.

  baseline_mistral      = raw/generations.jsonl            (60: original buggy prompt, no guardrail, mistral:7b)
  fixed_mistral_A_only  = raw_v2/mistral_A_guardrail.jsonl  (20: fixed prompt + code guardrail, mistral:7b, scenario A only --
                                                              B/C not re-run since they were already 100% pre-fix and the
                                                              guardrail is a no-op on already-correct output)
  fixed_llama32_3b      = raw_v2/llama32_3b_{A,B,C}.jsonl   (60: fixed prompt + code guardrail, llama3.2:3b -- the new default)

Writes llm_eval/llm_local_eval_results_v2.xlsx and llm_eval/figures/05-07_*.png
"""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import score_record
from scenarios import SCENARIOS

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
XLSX_PATH = BASE_DIR / "llm_local_eval_results_v2.xlsx"
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

CONFIGS = {
    "baseline_mistral": {
        "model": "mistral:7b-instruct-q4_K_M", "fixed_prompt": False, "guardrail": False,
        "files": {"A_mild_stable": "raw/generations.jsonl", "B_moderate_declining": "raw/generations.jsonl", "C_severe_rapid": "raw/generations.jsonl"},
    },
    "fixed_mistral": {
        "model": "mistral:7b-instruct-q4_K_M", "fixed_prompt": True, "guardrail": True,
        "files": {"A_mild_stable": "raw_v2/mistral_A_guardrail.jsonl"},  # B/C not re-run, see module docstring
    },
    "fixed_llama32_3b": {
        "model": "llama3.2:3b", "fixed_prompt": True, "guardrail": True,
        "files": {"A_mild_stable": "raw_v2/llama32_3b_A.jsonl", "B_moderate_declining": "raw_v2/llama32_3b_B.jsonl", "C_severe_rapid": "raw_v2/llama32_3b_C.jsonl"},
    },
}

COLOR_BASELINE = "#e34948"   # red -- had the bug
COLOR_FIXED_MISTRAL = "#eda100"  # yellow -- fixed, old model
COLOR_FIXED_LLAMA = "#1baf7a"    # aqua -- fixed, new default
CONFIG_COLORS = {"baseline_mistral": COLOR_BASELINE, "fixed_mistral": COLOR_FIXED_MISTRAL, "fixed_llama32_3b": COLOR_FIXED_LLAMA}
CONFIG_LABELS = {"baseline_mistral": "Baseline\n(mistral, buggy prompt)", "fixed_mistral": "Fixed prompt+guardrail\n(mistral)", "fixed_llama32_3b": "Fixed prompt+guardrail\n(llama3.2:3b, new default)"}
INK, SECONDARY_INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def embed(text):
    r = requests.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text}, timeout=30)
    r.raise_for_status()
    return np.array(r.json()["embedding"])


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_config_df(config_name, cfg):
    seen_files = {}
    rows = []
    for scenario, relpath in cfg["files"].items():
        if relpath not in seen_files:
            with open(BASE_DIR / relpath, encoding="utf-8") as f:
                seen_files[relpath] = [json.loads(l) for l in f]
        for rec in seen_files[relpath]:
            if rec["scenario"] != scenario:
                continue
            s = score_record(rec["text"], SCENARIOS[scenario])
            rows.append({
                "config": config_name, "scenario": scenario, "run": rec["run"], "model": rec["model"],
                "seconds": rec["seconds"], "accuracy_score": s["accuracy_score"], "faithful": s["faithful"],
                "has_hallucination": s["has_hallucination"], "caretaker_correct": s["caretaker_correct"],
                "guardrail_activated": "To be clear" in rec["text"], "text": rec["text"],
            })
    return pd.DataFrame(rows)


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_INK)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    dfs = {name: load_config_df(name, cfg) for name, cfg in CONFIGS.items()}
    all_df = pd.concat(dfs.values(), ignore_index=True)

    summary_rows = []
    for name, df in dfs.items():
        summary_rows.append({
            "config": name, "model": df.model.iloc[0], "n_runs": len(df),
            "accuracy_mean": df.accuracy_score.mean(), "faithful_rate": df.faithful.mean(),
            "hallucination_rate": df.has_hallucination.mean(), "caretaker_correct_rate": df.caretaker_correct.mean(),
            "guardrail_activation_rate": df.guardrail_activated.mean(), "mean_seconds": df.seconds.mean(),
        })
    summary = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Before_After_Summary", index=False)
        all_df.drop(columns=["text"]).to_excel(writer, sheet_name="Raw_Scores", index=False)
        all_df.to_excel(writer, sheet_name="Raw_With_Text", index=False)
    print(f"Wrote {XLSX_PATH}")
    print(summary.to_string(index=False))

    # Chart: caretaker-correctness before/after/final, latency before/after/final
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=SURFACE)
    style_ax(ax1); style_ax(ax2)
    names = list(CONFIGS.keys())
    x = np.arange(len(names))
    colors = [CONFIG_COLORS[n] for n in names]

    care_rates = [dfs[n].caretaker_correct.mean() * 100 for n in names]
    ax1.bar(x, care_rates, width=0.55, color=colors)
    for i, v in enumerate(care_rates):
        ax1.annotate(f"{v:.0f}%", (x[i], v + 1.5), ha="center", fontsize=11, fontweight="bold", color=INK)
    ax1.set_xticks(x); ax1.set_xticklabels([CONFIG_LABELS[n] for n in names], fontsize=8.5, color=INK)
    ax1.set_ylabel("Caretaker-recommendation correctness (%)", color=INK)
    ax1.set_ylim(0, 112)
    ax1.set_title("The fix: caretaker fact correctness", color=INK, fontsize=12)

    latency = [dfs[n].seconds.mean() for n in names]
    ax2.bar(x, latency, width=0.55, color=colors)
    for i, v in enumerate(latency):
        ax2.annotate(f"{v:.1f}s", (x[i], v + 0.5), ha="center", fontsize=11, fontweight="bold", color=INK)
    ax2.set_xticks(x); ax2.set_xticklabels([CONFIG_LABELS[n] for n in names], fontsize=8.5, color=INK)
    ax2.set_ylabel("Mean seconds per generation", color=INK)
    ax2.set_title("The speedup: generation latency", color=INK, fontsize=12)

    plt.tight_layout()
    out = FIG_DIR / "05_before_after_fix.png"
    plt.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
