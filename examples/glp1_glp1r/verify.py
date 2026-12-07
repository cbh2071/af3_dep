"""Check the packaged example, or the corresponding AF3 output directory."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

example = Path(__file__).resolve().parent
job = json.loads((example / "job.json").read_bytes())
receptor, peptide = (entry["protein"] for entry in job["sequences"])
msa = (example / receptor["unpairedMsaPath"]).read_bytes()
expected = "fb6c1d57173defd022f8ed4a7a93bb70584cf38b04f2a3cb991611737f30329f"


def check(ok, message):
    if not ok:
        sys.exit(message)


check(hashlib.sha256(msa).hexdigest() == expected, "Unexpected packaged MSA hash")
check(sum(line.startswith(b">") for line in msa.splitlines()) == 7479, "Unexpected MSA depth")
check(msa.splitlines()[1].decode() == receptor["sequence"], "MSA query mismatch")
check(len(receptor["sequence"]) == 440 and len(peptide["sequence"]) == 31, "Unexpected sequence lengths")
print("Input OK: 440 + 31 residues, 7479 receptor MSA entries")
if len(sys.argv) == 2:
    folder = Path(sys.argv[1])
    name = job["name"]
    runtime = json.loads((folder / f"{name}_data.json").read_bytes())
    chains = [entry["protein"] for entry in runtime["sequences"]]
    check(runtime["modelSeeds"] == [1], "Unexpected seeds")
    check([c["sequence"] for c in chains] == [receptor["sequence"], peptide["sequence"]], "Runtime sequence mismatch")
    check(chains[0]["unpairedMsa"].encode() == msa, "Runtime receptor MSA mismatch")
    check(chains[1]["unpairedMsa"] == "" and all(c["pairedMsa"] == "" and c["templates"] == [] for c in chains), "Runtime MSA/template settings differ")
    with (folder / f"{name}_ranking_scores.csv").open() as stream:
        scores = list(csv.DictReader(stream))
    check(len(scores) == 1 and (scores[0]["seed"], scores[0]["sample"]) == ("1", "0")
          and math.isfinite(float(scores[0]["ranking_score"])), "Unexpected sample or ranking")
    tag = "seed-1_sample-0"
    cif = folder / tag / f"{name}_{tag}_model.cif"
    check(b"_atom_site.Cartn_x" in cif.read_bytes(), "Missing CIF coordinates")
    print(f"Output OK: {cif}, ranking_score={scores[0]['ranking_score']}")
elif len(sys.argv) != 1:
    sys.exit("Usage: python3 verify.py [AF3_JOB_OUTPUT_DIRECTORY]")
