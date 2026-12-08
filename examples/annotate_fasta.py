"""
Annotate every sequence in a FASTA file and save one JSON result per record.

    python examples/annotate_fasta.py proteins.fasta results/ \
        --question "What is the molecular function of this protein?"

Records run one after another; a record whose result already exists is skipped,
so an interrupted run picks up where it stopped.
"""
import argparse
import json
import re
from pathlib import Path

from Bio import SeqIO

from sequora import analyze_sequence


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fasta")
    ap.add_argument("outdir")
    ap.add_argument("--question", default=None)
    ap.add_argument("--preset", default="balanced_sonnet")
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for record in SeqIO.parse(a.fasta, "fasta"):
        out = outdir / (re.sub(r"[^\w.-]", "_", record.id) + ".json")
        if out.exists():
            continue
        result = analyze_sequence(str(record.seq), preset=a.preset, context=a.question)
        out.write_text(json.dumps(result, indent=2, default=str))
        claims = (result.get("calibrated") or result).get("claims", [])
        print(f"{record.id}: {len(claims)} claims, ${result.get('total_cost_usd') or 0:.2f}")


if __name__ == "__main__":
    main()
