"""Archive completed score studies without large regenerable predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile

from gru_stop.contracts import ROOT


def pack(results, output):
    roots=[Path(r).expanduser().resolve() for r in results]
    dest=Path(output).expanduser().resolve()
    for root in roots:
        if root==dest or root in dest.parents:raise ValueError("Put the archive outside the result directories")
        r=json.loads((root/"results.json").read_text())
        if not r.get("completed"):raise ValueError("Finish the study before packaging")
    dest.parent.mkdir(parents=True,exist_ok=True)
    temporary=dest.with_suffix(dest.suffix+".tmp")
    def keep(member):
        if member.issym() or member.islnk() or any(p in ("predictions","features","__pycache__") for p in Path(member.name).parts):return None
        return member
    try:
        with tarfile.open(temporary,"w:gz") as tar:
            for root in roots:tar.add(root,arcname=root.name,filter=keep)
            for name in ("source_provenance.json","METHODS.md","VALIDATION.md"):
                if (ROOT/name).exists():tar.add(ROOT/name,arcname="provenance/"+name)
            tar.add(ROOT/"data_splits",arcname="provenance/data_splits",filter=keep)
        temporary.replace(dest)
    finally:temporary.unlink(missing_ok=True)
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",nargs="+",required=True)
    p.add_argument("--output",required=True)
    args=p.parse_args();print(pack(args.results,args.output))


if __name__ == "__main__":
    main()
