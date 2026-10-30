"""Audit chain (dermaguard/audit.py): an intact chain verifies; any edit, insertion, deletion or
reordering is caught at the first altered entry; the Merkle root commits to the whole run.

Run:  python -m unittest tests.test_audit -v
"""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.audit import GENESIS, AuditChain, _entry_hash, load, merkle_root, system_fingerprint, verify  # noqa: E402


def record(i, decision="AUTO_TRIAGE"):
    return {"image_id": f"ISIC_{i:07d}", "csv_row": {"image_id": f"ISIC_{i:07d}", "prediction": "nv", "decision": decision},
            "A6_final": {"trace": {"rule": "R4" if decision == "AUTO_TRIAGE" else "R2"}}, "A2_diagnosis": {"confidence": 0.91}}


def build(n=5, path=None):
    chain = AuditChain(path, system_fingerprint(["sha-a", "sha-b"]))
    recs = [record(i, "REFER" if i % 2 else "AUTO_TRIAGE") for i in range(n)]
    for i, r in enumerate(recs):
        chain.append(r, f"{i:064x}", {"age": "50", "sex": "male"})
    return chain, recs


class AuditChainTest(unittest.TestCase):
    def test_intact_chain_verifies_with_records(self):
        chain, recs = build()
        res = verify(chain.entries, recs)
        self.assertTrue(res["ok"], res["problems"])
        self.assertEqual(res["head"], chain.head)
        self.assertEqual(chain.entries[0]["prev"], GENESIS)
        self.assertEqual(chain.entries[3]["decision"], "REFER")
        self.assertEqual(chain.entries[3]["rule"], "R2")

    def test_edited_decision_is_caught_even_if_its_hash_is_recomputed(self):
        chain, _ = build()
        forged = copy.deepcopy(chain.entries)
        forged[2]["decision"] = "REFER"
        self.assertEqual(verify(forged)["first_bad"], 2)
        forged[2]["hash"] = _entry_hash(forged[2])
        res = verify(forged)
        self.assertFalse(res["ok"])
        self.assertEqual(res["first_bad"], 3)  # the next link no longer matches
        self.assertNotEqual(res["merkle_root"], verify(chain.entries)["merkle_root"])

    def test_deleted_inserted_reordered_entries_are_caught(self):
        chain, _ = build()
        e = chain.entries
        self.assertFalse(verify(e[:2] + e[3:])["ok"])
        self.assertFalse(verify(e[:2] + [e[1]] + e[2:])["ok"])
        self.assertFalse(verify([e[0], e[2], e[1], e[3], e[4]])["ok"])

    def test_changed_case_record_is_caught(self):
        chain, recs = build()
        recs = copy.deepcopy(recs)
        recs[4]["A2_diagnosis"]["confidence"] = 0.99
        res = verify(chain.entries, recs)
        self.assertFalse(res["ok"])
        self.assertEqual(res["first_bad"], 4)

    def test_file_round_trip_and_continuation(self):
        path = Path(tempfile.mkdtemp()) / "chain.jsonl"
        chain, recs = build(3, path)
        records_path = path.with_name("records.jsonl")
        records_path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        self.assertTrue(verify(load(path), load(records_path))["ok"])
        again = AuditChain(path, chain.system)  # a restarted server continues the same chain
        again.append(record(9), "f" * 64)
        self.assertEqual(len(load(path)), 4)
        self.assertTrue(verify(load(path))["ok"])

    def test_merkle_root(self):
        self.assertEqual(merkle_root([]), GENESIS)
        self.assertEqual(merkle_root(["a" * 64]), "a" * 64)
        self.assertNotEqual(merkle_root(["a" * 64, "b" * 64]), merkle_root(["b" * 64, "a" * 64]))

    def test_no_pixels_or_metadata_values_are_stored(self):
        chain, _ = build(1)
        text = json.dumps(chain.entries[0])
        self.assertNotIn("male", text)
        self.assertNotIn('"50"', text)


if __name__ == "__main__":
    unittest.main()
