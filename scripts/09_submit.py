"""Submit: build the Day 1 payload from metrics.json and POST it to the organizers' API.

Safety rules (docs/PLAN.md section 11, issue #4):
  --dry-run writes outputs/submission/payload.json only. Nothing is sent.
  --live performs ONE submission flow: token from env JAI_API_TOKEN (never
  written to disk or printed), endpoint from configs/api.json (git-ignored,
  must be https), 30 s timeout, up to 3 retries with exponential backoff on
  5xx and on connection errors known to precede processing - never on 4xx,
  and never after an ambiguous failure such as a read timeout. All attempts
  carry one Idempotency-Key. Request (token redacted) and response are
  logged under outputs/submission/.
  With neither flag the script refuses: dry-run first, team review, then live.

The organizer payload schema was still pending when this was written, so
to_organizer_payload() is the single adapter to the organizer schema.

Usage:
  python scripts/09_submit.py --dry-run
  JAI_API_TOKEN=... python scripts/09_submit.py --live
"""

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.labels import CLASSES


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_payload(metrics: dict) -> dict:
    """Our Day 1 summary payload, built only from measured metrics."""
    full, meta = metrics["full"], metrics["meta"]
    payload = {
        "team_id": None,  # filled from configs/api.json in to_organizer_payload
        "model": meta.get("model"),
        "checkpoint_sha256": meta.get("checkpoint_sha256"),
        "n_val": meta["n_cases"],
        "n_evaluated": full["n"],
        "accuracy": full["accuracy"],
        "balanced_accuracy": full["balanced_accuracy"],
        "macro_f1": full["macro_f1"],
        "weighted_f1": full["weighted_f1"],
        "per_class": full["per_class"],
        "macro_roc_auc": full["roc_auc_macro"],
        "melanoma_sensitivity": full["melanoma"]["sensitivity"],
        "high_risk_sensitivity": full["high_risk"]["sensitivity"],
        "ece": full["ece"],
        "brier": full["brier"],
        "quality_counts": meta["quality_counts"],
        "quality_per_check_flag_rates": (metrics.get("quality") or {}).get("per_check_flag_rates"),
        "reliability_counts": meta["reliability_counts"],
        "classes": CLASSES,
        "disclaimer": "Research prototype; not a clinically validated diagnostic device.",
    }
    if metrics.get("lesion_disjoint") is not None:
        d = metrics["lesion_disjoint"]
        payload["lesion_disjoint"] = {
            "n": d["n"], "accuracy": d["accuracy"],
            "balanced_accuracy": d["balanced_accuracy"], "macro_f1": d["macro_f1"],
        }
    return payload


def to_organizer_payload(payload: dict, config: dict) -> dict:
    """Single adapter to the organizers' schema. Until that schema is known the
    payload above is sent as-is, with team_id filled from the local config."""
    out = dict(payload)
    out["team_id"] = config.get("team_id")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="write payload.json only, send nothing")
    ap.add_argument("--live", action="store_true", help="perform the single live submission")
    ap.add_argument("--config", default=str(ROOT / "configs/api.json"))
    ap.add_argument("--metrics", default=str(ROOT / "outputs/metrics/metrics.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs/submission"))
    args = ap.parse_args()

    if args.dry_run == args.live:
        raise SystemExit("choose exactly one: --dry-run (writes payload.json, sends nothing) "
                         "or --live (the single team-reviewed submission)")

    config = load_json(args.config) if Path(args.config).exists() else {}
    payload = to_organizer_payload(build_payload(load_json(args.metrics)), config)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "payload.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out / 'payload.json'}")
    if args.dry_run:
        print("dry run: nothing was sent. The team reviews payload.json before --live.")
        return

    endpoint = str(config.get("endpoint") or "")
    if not endpoint.startswith("https://") or "<pending" in endpoint:
        raise SystemExit("configs/api.json needs a real https:// endpoint - "
                         "get it from the organizers first (the token is never sent over http)")
    token = os.environ.get("JAI_API_TOKEN")
    if not token:
        raise SystemExit("JAI_API_TOKEN is not set in the environment")

    import requests

    timeout = float(config.get("timeout_s", 30))
    max_retries = int(config.get("max_retries", 3))
    total_attempts = 1 + max_retries  # the initial POST plus up to max_retries retries
    # One idempotency key for the whole submission, reused across retries, so a
    # retry after an ambiguous failure cannot create a duplicate submission.
    idempotency_key = uuid.uuid4().hex
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
               "Idempotency-Key": idempotency_key}
    log = {"endpoint": endpoint, "headers": {"Authorization": "Bearer <redacted>",
                                             "Content-Type": "application/json",
                                             "Idempotency-Key": idempotency_key},
           "attempts": []}
    response_body = None
    for attempt in range(1, total_attempts + 1):
        try:
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=timeout)
        except (requests.ConnectionError, requests.ConnectTimeout) as e:
            # The request never reached the server, so a retry cannot duplicate it.
            log["attempts"].append({"attempt": attempt, "error": f"{type(e).__name__}: {e}"})
            if attempt == total_attempts:
                (out / "request_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
                raise SystemExit(f"submission failed after {total_attempts} attempts: {e}")
            time.sleep(2 ** attempt)
            continue
        except requests.RequestException as e:
            # Ambiguous failure (e.g. a read timeout after the server may have
            # accepted the POST): do not retry blindly and risk a duplicate.
            log["attempts"].append({"attempt": attempt, "error": f"{type(e).__name__}: {e}",
                                    "note": "ambiguous failure - not retried"})
            (out / "request_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
            raise SystemExit(f"submission outcome unknown ({type(e).__name__}: {e}); not retried. "
                             "Check with the organizers before submitting again.")
        log["attempts"].append({"attempt": attempt, "status": resp.status_code})
        if resp.status_code >= 500 and attempt < total_attempts:
            time.sleep(2 ** attempt)
            continue
        response_body = {"status": resp.status_code, "body": resp.text}
        break

    (out / "request_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    (out / "response.json").write_text(json.dumps(response_body, indent=2), encoding="utf-8")
    print(f"submitted: HTTP {response_body['status']} (log + response in {out})")
    if response_body["status"] >= 400:
        raise SystemExit("organizer API returned an error status - see outputs/submission/response.json")


if __name__ == "__main__":
    main()
