# DermaGuard — 3-minute demo script (issue #76)

Exactly 3 minutes at a natural speaking pace (~135 words/minute; the spoken
text below is ~395 words). Two dashboard cases, chosen in advance from the
dry-run records (`case_records.jsonl` on the event laptop):

- **Case 1 — melanoma → REFER via an A5 veto.** Pick a mel case whose record
  shows an A5 trigger (e.g. `model_disagreement` or
  `lesion_suspicion_vs_benign`) and final decision REFER.
- **Case 2 — nevus → AUTO_TRIAGE.** Pick an nv case with decision
  AUTO_TRIAGE, all members agreeing, no A5 triggers.

Rehearse with the actual two cases open in the worklist before the slot.
Every number spoken is in `docs/number_sources.md`.

---

**0:00–0:25 — Introduction and problem**

> "This is DermaGuard. When a dermoscopy photo arrives, the first question
> is not 'what is this?' — it is: 'does a specialist need to see this case
> urgently, and is the photo even good enough to judge?' A missed melanoma
> is the costly error, so the routing has to be safe —
> and explained."

*[Screen: dashboard intro panel, six-agent table visible.]*

**0:25–0:55 — Architecture**

> "Six agents, one job each. A1 checks the photo itself — blur, glare, hair,
> framing — and can send it back for a retake. A2 is a three-model ensemble
> predicting one of seven classes, with calibrated probabilities and a
> conformal set. A3 measures the lesion's own shape and colour. A4 adds age,
> sex and site. A5 hunts for conflicts between the agents, and A6 applies
> four fixed rules to reach one decision."

*[Screen: point along the agent table, A1 → A6.]*

**0:55–1:45 — Live demo: the melanoma case**

*[Action: click Case 1 in the worklist. Let the report load; point at the
agent chain, then the A5 section, then the A6 "not chosen" table.]*

> "First case. Follow the chain at the top: quality passes, and A2 predicts
> melanoma — but the three models do not fully agree, and the rest of the
> evidence does not line up cleanly behind it. That conflict is
> exactly what A5 exists for: it vetoes. So A6 lands on REFER, rule R2, and
> the report shows the rejected option and why — AUTO_TRIAGE, not
> chosen because of the safety veto."

**1:45–2:20 — A3 and the segmentation outline**

*[Action: scroll to the submitted image; the blue A3 outline is on. Toggle it
off and on once with "Show A3 outline".]*

> "Stay with this case and look at the image. The blue outline is exactly
> what A3 segmented — so every A3 number — the asymmetry, the
> border irregularity, the colours it counted, can be checked against what
> the agent actually saw. And when the segmentation is not trustworthy —
> the lesion runs off the edge, or hair covers it — A3 withholds its score
> and says why, instead of inventing a number."

**2:20–2:45 — The nevus case, and the measured effect**

*[Action: click Case 2 in the worklist.]*

> "Second case, a nevus. Quality passes, all three models agree, no agent
> conflicts, the calibrated risk is low — AUTO_TRIAGE, rule R4. This is
> what the safety layer buys, measured out-of-fold on the full eval set:
> wrong auto-triages fell from forty-nine to twenty-seven, and auto-triage
> accuracy rose to 0.977 — against a target we declared in advance."

**2:45–3:00 — Limitations and close**

> "The honest limits: these are development-set numbers, the dry-run figures
> are labelled optimistic in our own report, and this is a research
> prototype — not a diagnostic device. It never trained on the hidden set.
> DermaGuard: every case routed, every route explained. Thank you."

---

Fallbacks: if the dashboard is down, run the same two cases in the Streamlit
demo (`app/demo.py`); if that fails too, walk the saved dry-run records
(`outputs/` from the dry run) and say so plainly. Never describe a case the
screen is not showing.
