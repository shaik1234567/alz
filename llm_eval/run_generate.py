"""
Generation phase: calls the app's real ClinicalNarrator.generate_summary()
(local Ollama, mistral:7b-instruct-q4_K_M) N_RUNS times per scenario, saving
every raw output plus timing to raw/generations.jsonl.

Run from repo root: python llm_eval/run_generate.py
"""
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from backend.llm.clinical_narrator import ClinicalNarrator
from backend.llm.client import OllamaClient
from scenarios import SCENARIOS, N_RUNS

OUT_PATH = Path(__file__).resolve().parent / "raw" / "generations.jsonl"


def main():
    client = OllamaClient()
    if not client.is_available():
        raise RuntimeError("Ollama is not reachable at localhost:11434")
    if not client.model_is_pulled():
        raise RuntimeError(f"Model {client.model} is not pulled")

    narrator = ClinicalNarrator(client=client)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total = len(SCENARIOS) * N_RUNS
    done = 0
    t_start = time.time()

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for scenario_name, data in SCENARIOS.items():
            for run_idx in range(N_RUNS):
                t0 = time.time()
                narrator.invalidate_cache()  # force real re-check each run, no stale cache
                text = narrator.generate_summary(data)
                dt = time.time() - t0
                record = {
                    "scenario": scenario_name,
                    "run": run_idx,
                    "model": client.model,
                    "seconds": round(dt, 2),
                    "text": text,
                }
                f.write(json.dumps(record) + "\n")
                f.flush()
                done += 1
                elapsed = time.time() - t_start
                eta = (elapsed / done) * (total - done)
                print(f"[{done}/{total}] {scenario_name} run={run_idx} ({dt:.1f}s)  elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m", flush=True)

    print(f"\nDone. {total} generations -> {OUT_PATH}")


if __name__ == "__main__":
    main()
