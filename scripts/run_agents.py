import argparse
from src.agents.graph import run_agent_graph


def main():
    parser = argparse.ArgumentParser(description="Run the 4-node AgentWeather LangGraph pipeline.")
    parser.add_argument(
        "--mode",
        choices=["hourly", "daily"],
        default="hourly",
        help="Execution mode: 'daily' always generates a news report; 'hourly' generates one on new alerts.",
    )
    parser.add_argument(
        "--source",
        choices=["hopsworks", "local"],
        default="hopsworks",
        help="Feature source (hopsworks or local backfill CSV).",
    )
    parser.add_argument(
        "--local-path",
        default="data/processed/backfill_features.csv",
        help="Local feature CSV path when --source local.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip Hopsworks Feature Store log writes (still logs locally under artifacts/logs/).",
    )
    parser.add_argument(
        "--auto-retrain",
        action="store_true",
        help="Automatically execute local retraining if drift crosses threshold and GitHub Actions dispatch is unavailable.",
    )
    args = parser.parse_args()

    state = run_agent_graph(
        mode=args.mode,
        source=args.source,
        local_path=args.local_path,
        push_to_hopsworks=not args.dry_run,
        auto_retrain=args.auto_retrain,
    )

    print(f"\n[AGENTS] Run ID: {state['run_id']} | Target UTC: {state['target_timestamp']}")
    print("[AGENTS] 24h Forecasts:")
    for k, v in state["forecasts"].items():
        print(f"  - {k:18s}: {v}")

    print(f"\n[AGENTS] Alerts triggered: {len(state['alerts'])}")
    for a in state["alerts"]:
        print(f"  - [{a['severity']}] {a['condition']} ({a['metric']}={a['value']}, source={a['source']})")

    rep = state.get("weather_report", {})
    if rep.get("skipped"):
        print(f"\n[AGENTS] Weather Report: skipped ({rep.get('reason')})")
    else:
        print(f"\n[AGENTS] Weather Report ({rep.get('source')}, trigger={rep.get('trigger_reason')}):")
        print(f"  {rep.get('headline')}")

    drifted = [d for d in state.get("drift_events", []) if d["drifted"]]
    print(
        f"\n[AGENTS] Drift checks: {len(state.get('drift_events', []))} total, "
        f"{len(drifted)} drifted | retrain_triggered={state.get('retrain_triggered')}"
    )
    for d in drifted:
        print(
            f"  - DRIFT [{d['drift_type']}] {d['metric']}: score={d['score']} > {d['threshold']} "
            f"-> action={d['action_taken']}"
        )


if __name__ == "__main__":
    main()
