"""Retake guidance: plain-language, actionable fixes for quality failures.

Turns a QualityReport (from dermaguard.agents.quality) into instructions a
person taking the photo can actually follow: what is wrong with the image and
exactly what to do differently on the retake.

This is IMAGE-QUALITY guidance only. It says nothing about the lesion, any
diagnosis, or treatment, and it never replaces clinical judgement.
"""

from __future__ import annotations

# Per-check guidance. `problem` explains the finding in plain words; `actions`
# are concrete capture steps. Wording differs for warn (usable but improve)
# vs fail (retake needed) through the prefix the caller sees in `severity`.
GUIDANCE = {
    "blur": {
        "problem": "The image is out of focus, so fine surface detail is lost.",
        "actions": [
            "Hold the dermoscope/camera completely still and tap to focus on the lesion before capturing.",
            "Move slightly closer or farther until the lesion looks sharp on screen, then capture again.",
            "Clean the lens — a smudged lens looks exactly like blur.",
        ],
    },
    "exposure_dark": {
        "problem": "The image is too dark, so the lesion's colour and texture cannot be seen properly.",
        "actions": [
            "Increase the light: use the dermoscope's own illumination at full brightness or add room light.",
            "Avoid casting a shadow over the lesion while capturing.",
            "If the app allows it, raise exposure/brightness slightly and retake.",
        ],
    },
    "exposure_bright": {
        "problem": "Parts of the image are blown out to pure white, so detail in those areas is lost.",
        "actions": [
            "Reduce the light intensity or move the light slightly farther away.",
            "Angle the light so the brightest spot is not in the centre of the lesion.",
            "If the app allows it, lower exposure/brightness slightly and retake.",
        ],
    },
    "glare": {
        "problem": "Bright reflections (glare) are covering part of the lesion.",
        "actions": [
            "Change the angle between the light, the skin and the camera a little — glare moves with the angle.",
            "Use polarised/immersion mode if the dermoscope offers it, or a drop of immersion fluid/gel on the skin.",
            "Wipe excess gel or moisture off the skin surface and retake.",
        ],
    },
    "hair": {
        "problem": "Hair is covering part of the lesion, hiding the surface underneath.",
        "actions": [
            "Gently part or flatten the hair away from the lesion with a clean swab or gloved finger.",
            "A drop of immersion fluid/gel helps hold hair flat against the skin.",
            "If hair still covers the centre of the lesion, carefully trim (do not shave over) the few hairs in the way and retake.",
        ],
    },
    "fov": {
        "problem": "Too little of the frame is usable — the dermoscope ring or an obstruction fills much of the image.",
        "actions": [
            "Place the dermoscope flat and centred on the lesion so the whole circular view is visible.",
            "Check nothing (finger, hair, clothing) is blocking the edge of the lens.",
            "Retake with the lesion in the centre of the circle, not at its edge.",
        ],
    },
}

ERROR_GUIDANCE = {
    "problem": "The image file could not be read at all, so no quality check was possible.",
    "actions": [
        "Re-capture the image instead of re-sending the same file.",
        "If sending an existing photo, export it again as a standard JPEG/PNG — the current file may be corrupted or in an unsupported format.",
    ],
}


def retake_guidance(report) -> dict:
    """Build retake guidance from a QualityReport or its to_dict() form.

    Returns {"image_id", "status", "needs_retake", "summary", "items"} where
    items is a list of {"check", "flag", "problem", "actions"} for every
    non-ok check (worst first). PASS reports get an empty items list.
    """
    if not isinstance(report, dict):
        report = report.to_dict()
    status = report["status"]
    if status == "PASS":
        return {"image_id": report["image_id"], "status": status, "needs_retake": False,
                "summary": "Image quality is within the normal range; no retake needed.",
                "items": []}
    if status == "ERROR":
        return {"image_id": report["image_id"], "status": status, "needs_retake": True,
                "summary": "This image cannot be used. Please retake it.",
                "items": [{"check": "readable", "flag": "fail", **ERROR_GUIDANCE}]}

    items = []
    for name, check in report["checks"].items():
        flag = check["flag"]
        if flag == "ok" or name not in GUIDANCE:
            continue
        g = GUIDANCE[name]
        items.append({"check": name, "flag": flag,
                      "problem": g["problem"], "actions": list(g["actions"])})
    items.sort(key=lambda i: 0 if i["flag"] == "fail" else 1)  # fails first
    needs = status == "FAIL"
    summary = ("This image should be retaken before it is used."
               if needs else
               "This image is usable, but a retake following the tips below would be better.")
    return {"image_id": report["image_id"], "status": status,
            "needs_retake": needs, "summary": summary, "items": items}


def format_guidance(guidance: dict) -> str:
    """One plain-text block (for CLI/demo display)."""
    lines = [guidance["summary"]]
    for item in guidance["items"]:
        lines.append(f"- [{item['flag'].upper()}] {item['problem']}")
        lines.extend(f"    * {a}" for a in item["actions"])
    return "\n".join(lines)
