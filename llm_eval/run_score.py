"""
Scoring + reporting phase. Reads raw/generations.jsonl (60 generations: 3
scenarios x 20 runs of the app's real ClinicalNarrator.generate_summary()),
applies the checklist/hallucination scorer (scoring.py), computes an
embedding-based semantic-consistency score per scenario (local
nomic-embed-text via Ollama), and writes:

  llm_eval/llm_local_eval_results.xlsx   (Raw / Scenario_Summary / Overall sheets)
  llm_eval/figures/*.png                 (4 charts)

Run from repo root: python llm_eval/run_score.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scoring import score_record
from scenarios import SCENARIOS

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "raw" / "generations.jsonl"
FIG_DIR = BASE_DIR / "figures"
XLSX_PATH = BASE_DIR / "llm_local_eval_results.xlsx"
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

# dataviz skill categorical palette (light mode, slots 1-3, all-pairs validated)
COLOR_A = "#2a78d6"  # blue
COLOR_B = "#eb6834"  # orange
COLOR_C = "#1baf7a"  # aqua
SCENARIO_COLORS = {"A_mild_stable": COLOR_A, "B_moderate_declining": COLOR_B, "C_severe_rapid": COLOR_C}
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def embed(text: str) -> np.ndarray:
    r = requests.post(f"{OLLAMA_URL}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text}, timeout=30)
    r.raise_for_status()
    return np.array(r.json()["embedding"])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_records():
    records = []
    with open(RAW_PATH, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


def build_dataframe(records):
    rows = []
    for rec in records:
        data = SCENARIOS[rec["scenario"]]
        s = score_record(rec["text"], data)
        rows.append({
            "scenario": rec["scenario"],
            "run": rec["run"],
            "model": rec["model"],
            "seconds": rec["seconds"],
            "severity_correct": s["severity_correct"],
            "risk_factor_mentioned": s["risk_factor_mentioned"],
            "trend_correct": s["trend_correct"],
            "caretaker_correct": s["caretaker_correct"],
            "disclaimer_present": s["disclaimer_present"],
            "accuracy_score": s["accuracy_score"],
            "faithful": s["faithful"],
            "has_hallucination": s["has_hallucination"],
            "hallucinated_numbers": ", ".join(str(x) for x in s["hallucinated_numbers"]),
            "hallucination_terms": ", ".join(s["hallucination_terms"]),
            "word_count": s["word_count"],
            "text": rec["text"],
        })
    return pd.DataFrame(rows)


def compute_consistency(df: pd.DataFrame) -> dict:
    """Mean pairwise cosine similarity of embeddings, per scenario."""
    consistency = {}
    for scenario in SCENARIOS:
        texts = df[df.scenario == scenario].text.tolist()
        vecs = [embed(t) for t in texts]
        sims = [cosine(a, b) for a, b in combinations(vecs, 2)]
        consistency[scenario] = {
            "mean_pairwise_similarity": float(np.mean(sims)),
            "min_pairwise_similarity": float(np.min(sims)),
            "std_pairwise_similarity": float(np.std(sims)),
        }
        print(f"[consistency] {scenario}: mean={np.mean(sims):.4f} std={np.std(sims):.4f}", flush=True)
    return consistency


def build_summaries(df: pd.DataFrame, consistency: dict):
    rows = []
    for scenario in SCENARIOS:
        sub = df[df.scenario == scenario]
        rows.append({
            "scenario": scenario,
            "n_runs": len(sub),
            "accuracy_mean": sub.accuracy_score.mean(),
            "accuracy_std": sub.accuracy_score.std(),
            "faithful_rate": sub.faithful.mean(),
            "hallucination_rate": sub.has_hallucination.mean(),
            "severity_correct_rate": sub.severity_correct.mean(),
            "risk_factor_mentioned_rate": sub.risk_factor_mentioned.mean(),
            "trend_correct_rate": sub.trend_correct.mean(),
            "caretaker_correct_rate": sub.caretaker_correct.mean(),
            "disclaimer_present_rate": sub.disclaimer_present.mean(),
            "mean_seconds": sub.seconds.mean(),
            "mean_word_count": sub.word_count.mean(),
            "semantic_consistency_mean_cosine": consistency[scenario]["mean_pairwise_similarity"],
            "semantic_consistency_min_cosine": consistency[scenario]["min_pairwise_similarity"],
        })
    scenario_summary = pd.DataFrame(rows)

    overall = pd.DataFrame([{
        "n_total_runs": len(df),
        "n_scenarios": df.scenario.nunique(),
        "overall_accuracy_mean": df.accuracy_score.mean(),
        "overall_faithful_rate": df.faithful.mean(),
        "overall_hallucination_rate": df.has_hallucination.mean(),
        "overall_mean_semantic_consistency": np.mean([v["mean_pairwise_similarity"] for v in consistency.values()]),
        "overall_mean_seconds_per_generation": df.seconds.mean(),
        "model": df.model.iloc[0],
    }])
    return scenario_summary, overall


def write_excel(df, scenario_summary, overall):
    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        overall.to_excel(writer, sheet_name="Overall_Summary", index=False)
        scenario_summary.to_excel(writer, sheet_name="Scenario_Summary", index=False)
        df.to_excel(writer, sheet_name="Raw_Generations", index=False)
    print(f"Wrote {XLSX_PATH}")


def label_scenario(s):
    return {"A_mild_stable": "A: Mild / Stable", "B_moderate_declining": "B: Moderate / Declining",
            "C_severe_rapid": "C: Severe / Rapid decline"}[s]


def style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_INK)


def chart_accuracy_faithfulness(scenario_summary):
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=SURFACE)
    style_ax(ax)
    labels = [label_scenario(s) for s in scenario_summary.scenario]
    x = np.arange(len(labels))
    width = 0.35

    acc = scenario_summary.accuracy_mean.values * 100
    acc_std = scenario_summary.accuracy_std.fillna(0).values * 100
    faith = scenario_summary.faithful_rate.values * 100

    ax.bar(x - width / 2, acc, width, yerr=acc_std, capsize=4, label="Checklist accuracy (%)",
           color=[SCENARIO_COLORS[s] for s in scenario_summary.scenario], alpha=0.95)
    ax.bar(x + width / 2, faith, width, label="Fully faithful runs (%)",
           color=[SCENARIO_COLORS[s] for s in scenario_summary.scenario], alpha=0.55, hatch="//")

    for i, v in enumerate(acc):
        ax.annotate(f"{v:.0f}%", (x[i] - width / 2, v + 2), ha="center", fontsize=9, color=INK)
    for i, v in enumerate(faith):
        ax.annotate(f"{v:.0f}%", (x[i] + width / 2, v + 2), ha="center", fontsize=9, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_ylabel("Percent of 20 runs", color=INK)
    ax.set_ylim(0, 115)
    ax.set_title("Accuracy checklist score vs. fully-faithful rate\nmistral:7b-instruct-q4_K_M, 20 runs per scenario", color=INK, fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    plt.tight_layout()
    out = FIG_DIR / "01_accuracy_faithfulness.png"
    plt.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {out}")


def chart_hallucination(scenario_summary):
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor=SURFACE)
    style_ax(ax)
    labels = [label_scenario(s) for s in scenario_summary.scenario]
    x = np.arange(len(labels))
    rates = scenario_summary.hallucination_rate.values * 100
    colors = [CRITICAL if r > 0 else GOOD for r in rates]
    ax.bar(x, rates, width=0.5, color=colors)
    for i, v in enumerate(rates):
        ax.annotate(f"{v:.0f}%", (x[i], v + 1.5), ha="center", fontsize=10, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_ylabel("Percent of 20 runs flagged", color=INK)
    ax.set_ylim(0, max(10, rates.max() * 1.3))
    ax.set_title("Hallucination rate per scenario\n(ungrounded number or red-flag term detected)", color=INK, fontsize=12)
    plt.tight_layout()
    out = FIG_DIR / "02_hallucination_rate.png"
    plt.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {out}")


def chart_checklist_heatmap(scenario_summary):
    items = ["severity_correct_rate", "risk_factor_mentioned_rate", "trend_correct_rate",
             "caretaker_correct_rate", "disclaimer_present_rate"]
    item_labels = ["Severity stated\ncorrectly", "Risk factor\nmentioned", "Trend described\ncorrectly",
                   "Caretaker rec.\nstated correctly", "Consult-professional\ndisclaimer present"]
    labels = [label_scenario(s) for s in scenario_summary.scenario]
    mat = scenario_summary[items].values * 100

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(item_labels)))
    ax.set_xticklabels(item_labels, fontsize=8.5, color=INK)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9.5, color=INK)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if v > 55 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("% of 20 runs passing", color=SECONDARY_INK, fontsize=9)
    ax.set_title("Per-item checklist pass rate\n(the 5 required elements the prompt asks for)", color=INK, fontsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    out = FIG_DIR / "03_checklist_heatmap.png"
    plt.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {out}")


def chart_consistency(df, scenario_summary):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), facecolor=SURFACE)
    style_ax(ax1)
    style_ax(ax2)

    labels = [label_scenario(s) for s in scenario_summary.scenario]
    x = np.arange(len(labels))
    sim = scenario_summary.semantic_consistency_mean_cosine.values
    colors = [SCENARIO_COLORS[s] for s in scenario_summary.scenario]
    ax1.bar(x, sim, width=0.5, color=colors)
    for i, v in enumerate(sim):
        ax1.annotate(f"{v:.3f}", (x[i], v + 0.01), ha="center", fontsize=10, fontweight="bold", color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9, color=INK)
    ax1.set_ylabel("Mean pairwise cosine similarity\n(nomic-embed-text, 190 pairs/scenario)", color=INK)
    ax1.set_ylim(0, 1.05)
    ax1.set_title("Semantic consistency across 20 runs", color=INK, fontsize=11.5)

    data_by_scenario = [df[df.scenario == s].seconds.values for s in SCENARIOS]
    bp = ax2.boxplot(data_by_scenario, tick_labels=labels, patch_artist=True, widths=0.5)
    for patch, s in zip(bp["boxes"], SCENARIOS):
        patch.set_facecolor(SCENARIO_COLORS[s])
        patch.set_alpha(0.6)
    for median in bp["medians"]:
        median.set_color(INK)
    ax2.set_xticklabels(labels, fontsize=9, color=INK)
    ax2.set_ylabel("Seconds per generation", color=INK)
    ax2.set_title("Generation latency (CPU, mistral:7b-instruct-q4_K_M)", color=INK, fontsize=11.5)

    plt.tight_layout()
    out = FIG_DIR / "04_consistency_and_latency.png"
    plt.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    records = load_records()
    print(f"Loaded {len(records)} generations")
    df = build_dataframe(records)
    consistency = compute_consistency(df)
    scenario_summary, overall = build_summaries(df, consistency)
    write_excel(df, scenario_summary, overall)

    chart_accuracy_faithfulness(scenario_summary)
    chart_hallucination(scenario_summary)
    chart_checklist_heatmap(scenario_summary)
    chart_consistency(df, scenario_summary)

    print("\n=== OVERALL ===")
    print(overall.to_string(index=False))
    print("\n=== PER SCENARIO ===")
    print(scenario_summary[["scenario", "accuracy_mean", "faithful_rate", "hallucination_rate",
                             "semantic_consistency_mean_cosine", "mean_seconds"]].to_string(index=False))


if __name__ == "__main__":
    main()
