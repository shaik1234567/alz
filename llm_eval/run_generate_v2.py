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

import argparse

OUT_PATH = Path(__file__).resolve().parent / "raw_v2" / "generations.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Override model, e.g. llama3.2:3b")
    ap.add_argument("--out", default=None)
    ap.add_argument("--scenario", default=None, help="Restrict to one scenario key")
    args = ap.parse_args()

    client = OllamaClient(model=args.model) if args.model else OllamaClient()
    out_path = Path(args.out) if args.out else OUT_PATH
    scenarios = {args.scenario: SCENARIOS[args.scenario]} if args.scenario else SCENARIOS
    if not client.is_available():
        raise RuntimeError("Ollama is not reachable at localhost:11434")
    if not client.model_is_pulled():
        raise RuntimeError(f"Model {client.model} is not pulled")

    narrator = ClinicalNarrator(client=client)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(scenarios) * N_RUNS
    done = 0
    t_start = time.time()

    with open(out_path, "w", encoding="utf-8") as f:
        for scenario_name, data in scenarios.items():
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

    print(f"\nDone. {total} generations -> {out_path}")


if __name__ == "__main__":
    main()
