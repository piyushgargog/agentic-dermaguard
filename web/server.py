"""DermaGuard web backend: FastAPI serving the static UI and one analysis endpoint.

  GET  /              the single-page UI (web/static/index.html)
  GET  /api/health    liveness + whether the agents are loaded
  GET  /api/info      models, checkpoints, policy and disclaimer
  POST /api/analyze   multipart image -> quality report, ensemble diagnosis, triage
                      decision with reasons, Grad-CAM overlay (PNG data URL)
  GET  /api/audit     verify the hash-chained audit trail of this server's decisions
  GET  /api/operating-curve  risk-coverage curve + deployed point for the capacity planner (404 if absent)
  POST /api/run-summary  submission CSV (+ optional labels CSV) -> format checks, decision counts
                      and, with labels, accuracy, macro F1, confusion matrix, class-wise errors

Uploaded images are processed in memory/a temp file and never stored. Each decision appends one
hash-only line to an audit chain (dermaguard/audit.py): image SHA-256, decision, model/config hashes;
no pixels and no metadata values.
Run:  uvicorn web.server:app --host 0.0.0.0 --port 8000
Config (env): DERMAGUARD_RUNS (comma-separated run dirs, default: the two shipped runs that
exist), DERMAGUARD_DEVICE (cpu/cuda), DERMAGUARD_MAX_MB (default 15),
DERMAGUARD_AUDIT (audit chain file, default outputs/audit/web_audit.jsonl; "off" disables).
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from dermaguard import DISCLAIMER, __version__
from dermaguard.agents.quality import ImageQualityAgent
from dermaguard.labels import CLASS_NAMES, CLASSES, HIGH_RISK
from dermaguard.triage import TriagePolicy

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_RUNS = ["runs/effb0_s42", "runs/convnext_t_s42", "runs/effb3_s42"]
MAX_BYTES = int(float(os.environ.get("DERMAGUARD_MAX_MB", "15")) * 1024 * 1024)
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
MAX_CSV_BYTES = 2 * 1024 * 1024
# Risk-coverage curve written by scripts/18_fit_safety.py (committed copy first, local output second).
CURVE_FILES = [ROOT / "reports" / "risk_coverage.csv", ROOT / "outputs" / "safety" / "risk_coverage.csv"]

STATE: dict = {}
LOCK = threading.Lock()  # torch inference is not re-entrant enough for concurrent requests


def load_agents() -> None:
    from dermaguard.pipeline import SixAgentSystem

    runs = [r.strip() for r in os.environ.get("DERMAGUARD_RUNS", "").split(",") if r.strip()]
    runs = runs or [r for r in DEFAULT_RUNS if (ROOT / r / "model.pt").exists()]
    if not runs:
        raise RuntimeError("no model.pt found; set DERMAGUARD_RUNS or place runs/<name>/model.pt")
    system = SixAgentSystem([ROOT / r for r in runs], device=os.environ.get("DERMAGUARD_DEVICE"))
    STATE["system"] = system
    STATE["quality"], STATE["diagnosis"], STATE["policy"] = system.quality, system.diagnosis, system.triage
    STATE["runs"] = runs
    audit = os.environ.get("DERMAGUARD_AUDIT", str(ROOT / "outputs" / "audit" / "web_audit.jsonl"))
    if audit != "off":
        from dermaguard.audit import AuditChain, system_fingerprint
        STATE["audit"] = AuditChain(audit, system_fingerprint([a.sha for a in system.diagnosis.agents]))


@asynccontextmanager
async def lifespan(_app):
    load_agents()
    yield


app = FastAPI(title="Agentic DermaGuard", version=__version__, docs_url=None, redoc_url=None,
              openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
        "font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "agents_loaded": "diagnosis" in STATE, "version": __version__}


def _require_agents() -> None:
    """503 (not a 500 KeyError) when a request lands before lifespan loading
    finished or after a failed load."""
    if "diagnosis" not in STATE or "policy" not in STATE or "quality" not in STATE:
        raise HTTPException(503, "Agents are not loaded yet; try again in a moment.")


@app.get("/api/info")
def info():
    _require_agents()
    dx = STATE["diagnosis"]
    return {
        "version": __version__,
        "models": [{"model": a.meta["model"], "checkpoint_sha256": a.sha, "img_size": a.meta["img_size"],
                    "epochs": a.meta.get("epochs"), "selection": a.meta.get("selection")} for a in dx.agents],
        "ensemble": dx.name,
        "classes": [{"code": c, "name": CLASS_NAMES[c], "high_risk": c in HIGH_RISK} for c in CLASSES],
        "policy": STATE["policy"].to_dict(),
        "agents_available": STATE["system"].agents_available,
        "safety_policy": STATE["system"].safety.policy.to_dict(),
        "disclaimer": DISCLAIMER,
    }


def _gradcam_png(path) -> tuple[str | None, str | None]:
    """Grad-CAM from the explain model, drawn on exactly the view that model saw."""
    try:
        from torchvision import transforms as T

        from dermaguard.data import cache_short_side, cache_view
        from dermaguard.explain import gradcam, overlay
        from dermaguard.io import load_rgb

        agent = STATE["diagnosis"].explain_agent
        size = agent.meta["img_size"]
        img = cache_view(load_rgb(path), cache_short_side(size))
        shown = T.Compose([T.Resize(round(size * 256 / 224)), T.CenterCrop(size)])(img)
        cam, k, _ = gradcam(agent.model, agent.transform(img).unsqueeze(0).to(agent.device))
        buf = io.BytesIO()
        overlay(shown, cam).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), agent.meta["model"]
    except Exception:  # an explanation failure must not fail the analysis
        return None, None


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), case_id: str = Form(""), age: str = Form(""), sex: str = Form(""),
            localization: str = Form("")):
    _require_agents()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"Image is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
    except Image.DecompressionBombError:
        # A small file can declare enormous dimensions; PIL refuses to decode
        # it. That is a size problem, not a server error.
        raise HTTPException(413, "That image's dimensions are too large to process.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise HTTPException(415, "That file is not a readable image. Upload a JPEG or PNG dermoscopy image.")
    if fmt not in ALLOWED_FORMATS:
        raise HTTPException(415, f"Unsupported image format ({fmt}). Use JPEG or PNG.")

    name = Path(file.filename or "image").name[:120]
    clean_id = "".join(ch for ch in case_id.strip() if ch.isalnum() or ch in "-_.")[:60]
    image_id = clean_id or Path(name).stem or "image"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload.{fmt.lower()}"
        path.write_bytes(data)
        metadata = {"age": age or None, "sex": sex or None, "localization": localization or None}
        with LOCK:
            out = STATE["system"].analyze(image_id, path, metadata)
            gradcam_png, gradcam_model = _gradcam_png(path)
            from dermaguard.audit import sha256_bytes
            audit = STATE["audit"].append(out, sha256_bytes(data), metadata) if "audit" in STATE else None

    quality, diagnosis, members, final = out["A1_quality"], out["A2_diagnosis"], out["A2_members"], out["A6_final"]
    if diagnosis is None:
        raise HTTPException(415, "The image could not be analyzed. Upload a JPEG or PNG dermoscopy image.")
    probs = diagnosis["probabilities"]
    ranked = sorted(CLASSES, key=lambda c: -probs[c])
    return JSONResponse({
        "image_id": image_id,
        "filename": name,
        "elapsed_ms": round(1000 * (time.perf_counter() - t0)),
        "quality": quality,
        "diagnosis": {
            "predicted_class": diagnosis["predicted_class"],
            "class_name": CLASS_NAMES[diagnosis["predicted_class"]],
            "confidence": diagnosis["confidence"],
            "margin": diagnosis["margin"],
            "ranked": [{"code": c, "name": CLASS_NAMES[c], "probability": probs[c], "high_risk": c in HIGH_RISK}
                       for c in ranked],
            "members": members,
            "model": diagnosis["model"],
        },
        "triage": {"decision": final["decision"], "reasons": final["rationale"], "numbers": final["trace"]},
        "agents": {k: out.get(k) for k in ("agents_available", "A2_conformal", "A2_stability", "A2_uncertainty",
                                           "evidence_fusion", "A3_lesion", "A4_context", "A5_safety", "A6_final")},
        "csv_row": out["csv_row"],
        "audit": audit,
        "gradcam": gradcam_png,
        "gradcam_model": gradcam_model,
        "disclaimer": DISCLAIMER,
    })


def _read_csv_upload(upload: UploadFile, what: str) -> str:
    data = upload.file.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        raise HTTPException(413, f"The {what} is larger than 2 MB.")
    if not data:
        raise HTTPException(400, f"The {what} is empty.")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(415, f"The {what} is not a UTF-8 CSV file.")


@app.get("/api/audit")
def audit_status():
    """Recompute every hash and link of this server's audit chain."""
    if "audit" not in STATE:
        return {"enabled": False}
    from dermaguard.audit import verify

    with LOCK:
        res = verify(STATE["audit"].entries)
    return {"enabled": True, **res, "system_sha256": STATE["audit"].system.get("sha256")}


@app.get("/api/operating-curve")
def operating_curve():
    """Capacity planner data: the eval risk-coverage curve and the deployed operating point.
    Planning only; it never changes the deployed safety policy. Needs no models."""
    import csv
    import json

    path = next((p for p in CURVE_FILES if p.is_file()), None)
    if path is None:
        raise HTTPException(404, "No risk-coverage curve on this server (scripts/18_fit_safety.py writes it).")
    points = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pt = {}
            for k, v in row.items():
                try:
                    pt[k] = float(v) if v not in ("", None) else None
                except ValueError:
                    pt[k] = None
            if pt.get("coverage") is not None:
                points.append(pt)
    if not points:
        raise HTTPException(404, "The risk-coverage curve file has no usable rows.")
    policy = json.loads((ROOT / "configs" / "safety_policy.json").read_text())
    tau = float(policy["policy"]["tau_margin"])
    deployed = min(points, key=lambda p: abs((p.get("tau_margin") or 0.0) - tau))
    return {"points": points, "source": path.name,
            "deployed": {"tau_margin": tau, "target_auto_accuracy": policy.get("target_auto_accuracy"), "point": deployed},
            "note": "Planning estimate from eval (scripts/18_fit_safety.py). It does not change the deployed policy; "
                    "changing the policy is a documented refit (docs/PARAMETERS.md)."}


@app.post("/api/run-summary")
def run_summary(submission: UploadFile = File(...), labels: UploadFile | None = File(None)):
    """Demo numbers for a whole run. Needs no models, so it works while the agents load."""
    from dermaguard.run_summary import summarize

    sub = _read_csv_upload(submission, "submission CSV")
    lab = _read_csv_upload(labels, "labels CSV") if labels is not None and labels.filename else None
    try:
        return summarize(sub, lab)
    except ValueError as e:
        raise HTTPException(422, str(e))
