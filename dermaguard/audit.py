"""Tamper-evident audit chain for screening decisions (a hash chain, as in a blockchain ledger).

Every analysed case appends one entry to an append-only JSONL file:

    {seq, time_utc, image_id, image_sha256, metadata_sha256, record_sha256,
     prediction, decision, rule, system_sha256, prev, hash}

hash = sha256(canonical JSON of the entry without `hash`), and `prev` is the previous entry's hash
(GENESIS for the first). Changing, inserting, deleting or reordering any entry breaks every later
link, so `verify` pinpoints the first altered entry. `record_sha256` binds the full agent record
(all six agents' outputs and the rationale), `system_sha256` binds the exact checkpoints and
configs (`system_fingerprint`), and only hashes are stored: no pixels and no metadata values.

The Merkle root over the entry hashes is one 64-hex value that commits to the whole run. It is
written to the hidden-run manifest, so committing it before the upload proves afterwards that
the submitted decisions were not edited. This answers the record-keeping requirement for
high-risk AI systems (EU AI Act, Art. 12): every decision is traceable to its inputs, models and
policy, and the trail itself can be checked.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional

from .io import PROJECT_ROOT

GENESIS = "0" * 64
DECISION_CONFIGS = ("quality_thresholds.json", "class_bias.json", "triage_policy.json", "conformal.json",
                    "safety_policy.json", "lesion_model.json", "context_prior.json", "evidence.json")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def system_fingerprint(checkpoint_shas: list, config_dir=PROJECT_ROOT / "configs") -> dict:
    """The exact system that decided: checkpoint hashes + every config that changes a decision."""
    cfg = Path(config_dir)
    fp = {"checkpoints": list(checkpoint_shas),
          "configs": {name: sha256_file(cfg / name) for name in DECISION_CONFIGS}}
    fp["sha256"] = sha256_bytes(canonical(fp))
    return fp


def merkle_root(hashes: list) -> str:
    """Binary Merkle tree over hex hashes (the last node is paired with itself on odd levels)."""
    level = list(hashes) or [GENESIS]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [sha256_bytes((level[i] + level[i + 1]).encode()) for i in range(0, len(level), 2)]
    return level[0]


def _entry_hash(entry: dict) -> str:
    return sha256_bytes(canonical({k: v for k, v in entry.items() if k != "hash"}))


class AuditChain:
    """Append-only hash chain; in memory, or appended to a JSONL file (continued if it exists)."""

    def __init__(self, path=None, system: Optional[dict] = None):
        self.path = Path(path) if path else None
        self.system = system or {}
        self.entries: list[dict] = []
        if self.path and self.path.exists():
            self.entries = load(self.path)

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else GENESIS

    def append(self, record: dict, image_sha256: Optional[str], metadata: Optional[dict] = None) -> dict:
        row = record.get("csv_row") or {}
        trace = (record.get("A6_final") or {}).get("trace") or {}
        entry = {
            "seq": len(self.entries),
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "image_id": record.get("image_id"),
            "image_sha256": image_sha256,
            "metadata_sha256": sha256_bytes(canonical(metadata)) if metadata else None,
            "record_sha256": sha256_bytes(canonical(record)),
            "prediction": row.get("prediction"),
            "decision": row.get("decision"),
            "rule": trace.get("rule"),
            "system_sha256": self.system.get("sha256"),
            "prev": self.head,
        }
        entry["hash"] = _entry_hash(entry)
        self.entries.append(entry)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def summary(self) -> dict:
        return {"n": len(self.entries), "head": self.head,
                "merkle_root": merkle_root([e["hash"] for e in self.entries]),
                "system_sha256": self.system.get("sha256")}


def load(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify(entries: list[dict], records: Optional[list[dict]] = None) -> dict:
    """Recompute every hash and link; with `records`, also check each record_sha256.
    Returns {"ok", "n", "first_bad", "problems", "head", "merkle_root"}."""
    problems, first_bad, prev = [], None, GENESIS
    for i, e in enumerate(entries):
        issue = None
        if e.get("seq") != i:
            issue = f"entry {i}: seq is {e.get('seq')} (an entry was inserted, deleted or moved)"
        elif e.get("prev") != prev:
            issue = f"entry {i} ({e.get('image_id')}): prev does not match the hash of entry {i - 1}"
        elif _entry_hash(e) != e.get("hash"):
            issue = f"entry {i} ({e.get('image_id')}): content was changed after it was written"
        elif records is not None and (i >= len(records)
                                      or sha256_bytes(canonical(records[i])) != e.get("record_sha256")):
            issue = f"entry {i} ({e.get('image_id')}): the case record does not match record_sha256"
        if issue:
            problems.append(issue)
            first_bad = i if first_bad is None else first_bad
        prev = e.get("hash")
    if records is not None and len(records) != len(entries):
        problems.append(f"{len(records)} case records vs {len(entries)} audit entries")
    return {"ok": not problems, "n": len(entries), "first_bad": first_bad, "problems": problems[:20],
            "head": entries[-1]["hash"] if entries else GENESIS,
            "merkle_root": merkle_root([e["hash"] for e in entries])}
