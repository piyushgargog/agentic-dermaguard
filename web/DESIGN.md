# Clinical Report

**Brief.** Job: let a clinician-reviewer see, for one dermoscopy image, what each of six agents
observed and why the system chose AUTO_TRIAGE, REFER or RE_IMAGE, in under ten seconds.
Audience: a judging panel and a screening clinician, both sceptical, reading on a laptop or
projector. Tone: precise, sober, accountable. Not playful, not chatty, not decorative.
Constraints: vanilla HTML/CSS/JS, CSP self-only, no external fonts, WCAG AA, light + dark.
Default to avoid: the AI-assistant look (chat bubbles, serif hero, warm accent, centered
marketing copy), which is what the first version of this UI looked like.

This interface believes a screening result is a report, not a conversation. Its ancestors
are the pathology report and the radiology worklist: a header that identifies the case, a
row of findings, one stated conclusion, and a signature trail. Nothing on the page exists
to impress; everything exists to be checked.

It is a clinician's screening dashboard: the doctor enters a case (case ID, age, sex,
anatomical site, dermoscopy image) and runs the six agents; a session strip counts cases and
decisions; the worklist puts cases that need a human (REFER, RE_IMAGE) on top.

Space is tabular and dense but never cramped. The page is a left column for intake and the
worklist and a wide report column. The report reads top to
bottom in a fixed order: decision, agent chain, evidence per agent, rationale. Every block
sits on a hairline rule; alignment, not boxes, carries the structure.

The surface is paper-white with cool grey ink (a deep slate in dark mode, never pure black).
The UI itself is achromatic. Colour is reserved for clinical state only: green for
PASS / AUTO_TRIAGE, amber for WARN / REFER, red for FAIL / RE_IMAGE and safety vetoes, and
one muted blue for neutral links and focus. Because nothing else is coloured, a coloured
mark always means something.

Type is a plain humanist sans (Inter, bundled locally) for prose and labels, and a
monospaced face for every number, code and identifier: probabilities, thresholds, image
ids, class codes. Labels are small and quiet; values are what you read. No display serif,
no title case flourishes.

Motion is almost absent: a progress bar while the agents run, and nothing else. A
screening tool should feel steady.

**Is not:** a chat assistant, a marketing landing page, or a dashboard of bright cards.
Kills on sight: speech bubbles, gradients, emoji, big hero headlines, decorative icons.

**Run summary.** The same report grammar for a whole run: a stats row (cases, AUTO_TRIAGE
correct / incorrect, REFER, RE_IMAGE, accuracy, macro F1, high-risk auto-triaged), then the format
check, the confusion matrix (diagonal on a tint, zeros in grey ink) and class-wise errors.

**Audit line.** The status bar shows whether the server's audit chain verifies, and A6 shows the
entry hash: accountability is visible, not claimed.

**Signature move:** the agent chain. Six cells A1→A6 in one row like a lab panel; each shows
its verdict in mono, and only the agent whose rule decided the case is drawn in full ink
and state colour, while every other agent stays grey. You can see at a glance who decided.
