"""OPSIN name -> structure, the call used by the SI-reading scripts and the reader toolkit (SI S1.3.1, S1.3.2, S1.8).

OPSIN (https://github.com/dan2097/opsin, version 2.9.0 in this work) is an external Java program and is not shipped.
Download the command-line jar `opsin-cli-2.9.0-jar-with-dependencies.jar` (or the `opsin-cli-2.9.0.jar` build) and
point to it with --jar or the environment variable OPSIN_JAR. Java is taken from $JAVA, else from PATH.

    python opsin.py --jar <opsin-cli.jar> "2-phenyl-1,2,3,4-tetrahydroisoquinoline-1-carbonitrile" [...]
    python opsin.py --jar <opsin-cli.jar> --names names.txt --out names.smi

One SMILES per input name (an empty string where OPSIN fails), in input order.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def jar_path(jar=None):
    j = jar or os.environ.get("OPSIN_JAR")
    if not j or not Path(j).exists():
        sys.exit("OPSIN jar not found: pass --jar or set OPSIN_JAR (OPSIN is not shipped with this release)")
    return str(j)


def java_path():
    return os.environ.get("JAVA") or shutil.which("java") or "java"


def opsin(names, jar=None, timeout=3600):
    """SMILES for each name (line breaks inside a name are joined with a space); '' where OPSIN fails."""
    names = list(names)
    if not names:
        return []
    with tempfile.TemporaryDirectory() as td:
        fi, fo = Path(td) / "in.txt", Path(td) / "out.smi"
        fi.write_text("\n".join(n.replace("\n", " ") for n in names) + "\n", encoding="utf-8", errors="replace")
        subprocess.run([java_path(), "-jar", jar_path(jar), "-osmi", str(fi), str(fo)],
                       capture_output=True, timeout=timeout)
        res = fo.read_text(encoding="utf-8").split("\n") if fo.exists() else []
    return [s.strip() for s in (res + [""] * len(names))[:len(names)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="*")
    ap.add_argument("--names", type=Path, help="one name per line")
    ap.add_argument("--out", type=Path, help="write one SMILES per line instead of printing")
    ap.add_argument("--jar")
    a = ap.parse_args()
    names = list(a.name)
    if a.names:
        names += a.names.read_text(encoding="utf-8").split("\n")
    out = opsin(names, a.jar)
    if a.out:
        a.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        for n, s in zip(names, out):
            print(f"{s or 'OPSIN_FAILED'}\t{n}")


if __name__ == "__main__":
    main()
