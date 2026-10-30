"""Verify a hash-chained audit trail (dermaguard/audit.py).

  python scripts/20_verify_audit.py --chain outputs/hidden/audit_chain.jsonl \
      [--records outputs/hidden/case_records.jsonl] [--images data/hidden] [--expect-root <hex>]

Recomputes every entry hash and link, optionally each case record's hash, each image's hash, and
compares the Merkle root with the one committed before the upload. --tamper-demo shows what a
single edited decision does to the chain (in memory only; files are never changed).
Exit code 0 = intact, 1 = broken.
"""

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.audit import _entry_hash, load, sha256_file, verify  # noqa: E402
from dermaguard.data import index_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True)
    ap.add_argument("--records", default=None, help="case_records.jsonl of the same run")
    ap.add_argument("--images", default=None, help="image directory: re-hash every image")
    ap.add_argument("--expect-root", default=None, help="Merkle root committed before the upload")
    ap.add_argument("--tamper-demo", action="store_true")
    args = ap.parse_args()

    entries = load(args.chain)
    records = load(args.records) if args.records else None
    res = verify(entries, records)
    if args.images:
        index = index_images([Path(args.images)])
        for e in entries:
            if e["image_sha256"] != sha256_file(index.get(e["image_id"], "")):
                res["ok"] = False
                res["problems"].append(f"entry {e['seq']} ({e['image_id']}): image file does not match image_sha256")
    if args.expect_root and res["merkle_root"] != args.expect_root:
        res["ok"] = False
        res["problems"].append(f"Merkle root {res['merkle_root']} differs from the committed {args.expect_root}")

    print(f"entries: {res['n']}  head: {res['head']}  Merkle root: {res['merkle_root']}")
    print("AUDIT CHAIN INTACT" if res["ok"] else "AUDIT CHAIN BROKEN")
    for p in res["problems"]:
        print(f"  - {p}")

    if args.tamper_demo and len(entries) > 1:
        k = len(entries) // 2
        forged = copy.deepcopy(entries)
        forged[k]["decision"] = "AUTO_TRIAGE" if forged[k]["decision"] != "AUTO_TRIAGE" else "REFER"
        bad = verify(forged)
        print(f"\ntamper demo: changed the decision of entry {k} ({forged[k]['image_id']}) in memory")
        print(f"  -> {bad['problems'][0]}")
        forged[k]["hash"] = _entry_hash(forged[k])  # a careful forger also recomputes that entry's hash
        bad = verify(forged)
        print(f"  even with that entry's hash recomputed -> {bad['problems'][0]}")
        print(f"  and the Merkle root changes: {bad['merkle_root'][:16]}... vs {res['merkle_root'][:16]}...")
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
