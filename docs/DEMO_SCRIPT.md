# Demo script (Day 2)

The full 3-minute script and deck are Arvind's (#76). This file holds the
audit-chain segment (issue #87) so its exact commands live in one place;
fold it into the full script when #76 lands.

## Segment: the tamper-evident audit chain (Innovation #1)

**Say:** every decision the system makes is hash-chained to its image
bytes, its metadata, the full six-agent record, and the exact checkpoints
and configs that produced it. The Merkle root of the run commits to every
decision — and we committed that root to git *before* uploading the
submission, so the timeline itself proves the decisions were fixed before
any score came back.

**Show (live, ~30 seconds):**

```bash
# 1. The chain of the hidden-day run verifies end to end:
python scripts/20_verify_audit.py --chain outputs/hidden/audit_chain.jsonl \
    --records outputs/hidden/case_records.jsonl --images data/hidden
#    -> AUDIT CHAIN INTACT

# 2. Tamper demo: change ONE decision and watch it break —
#    even if the forger recomputes that entry's hash, the next
#    entry's prev-link no longer matches and the Merkle root changes.
python scripts/20_verify_audit.py --chain outputs/hidden/audit_chain.jsonl --tamper-demo
```

**Say:** a single edited decision is detected three ways — the entry's
own content hash, the next entry's chain link, and the Merkle root we
already committed. Nothing about a submitted decision can be quietly
rewritten after the fact.

*Verified 31 Oct on a real 5-case run: chain INTACT, root matched the
run's manifest.json, and the tamper demo flagged the changed entry, the
broken link at the next entry, and the changed Merkle root.*
