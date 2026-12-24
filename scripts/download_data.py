"""
Download the SABERES dataset from Zenodo and unpack it into data/.

    python scripts/download_data.py                  # uses ZENODO_RECORD below
    python scripts/download_data.py --record 1234567  # another record or version
    python scripts/download_data.py --sandbox --record 1234567   # sandbox.zenodo.org test record

After it finishes, data/municipalities_joinWeather/<State>/*.csv exists and
src/model_seq2seq.py can be run with its default --data-dir.
"""

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ZENODO_RECORD = "25590078"  # https://doi.org/10.5281/zenodo.25590078
ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record", default=ZENODO_RECORD, help="Zenodo record id")
    p.add_argument("--sandbox", action="store_true", help="Use sandbox.zenodo.org")
    p.add_argument("--dest", default=str(ROOT / "data"))
    args = p.parse_args()
    if args.record == "TODO":
        raise SystemExit("Set ZENODO_RECORD in this script or pass --record <id>.")

    host = "https://sandbox.zenodo.org" if args.sandbox else "https://zenodo.org"
    with urllib.request.urlopen(f"{host}/api/records/{args.record}") as r:
        record = json.load(r)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in record["files"]:
        if not f["key"].endswith(".zip"):
            continue
        zip_path = dest / f["key"]
        print(f"Downloading {f['key']} ...")
        urllib.request.urlretrieve(f["links"]["self"], zip_path)

        algo, expected = f["checksum"].split(":", 1)
        actual = hashlib.new(algo, zip_path.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"Checksum mismatch for {f['key']}")

        with zipfile.ZipFile(zip_path) as z:
            # zip layout: <package>/municipalities_joinWeather/<State>/*.csv
            for member in z.infolist():
                parts = Path(member.filename).parts
                if len(parts) < 2 or member.is_dir():
                    continue
                target = dest.joinpath(*parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(member))
        print(f"Unpacked into {dest}")


if __name__ == "__main__":
    main()
