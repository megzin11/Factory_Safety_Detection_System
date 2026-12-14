"""Check the original private experiment archive without extracting it into the project."""
import argparse
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path

from energy_report import integrate_energy_joules, load_telemetry


def verify(archive):
    manifest = Path(__file__).parent / "experiments/v1/manifest.json"
    expected = json.loads(manifest.read_text())["csv_sha256"]
    reference = {"telemetry_log.csv": 227.94202, "tele_noxai.csv": 317.87276,
                 "tele_xai.csv": 445.35362, "tele_xai2.csv": 345.69822}
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as folder:
        names = {n.replace(chr(92), "/"): n for n in z.namelist() if n.endswith(".csv")}
        if set(names) != set(expected) or len(names) != sum(n.endswith(".csv") for n in z.namelist()):
            raise SystemExit("CSV paths or file count differ from V1")
        for name, digest in expected.items():
            content = z.read(names[name])
            if hashlib.sha256(content).hexdigest() != digest:
                raise SystemExit(f"Checksum mismatch in {name}")
            if name in reference:
                log = Path(folder) / "sample.csv"
                log.write_bytes(content)
                times, utils, frames, *_ = load_telemetry(log, None, None)
                energy = integrate_energy_joules(times, utils, 2, 15)
                if not math.isclose(energy, reference[name], abs_tol=1e-5):
                    raise SystemExit(f"Energy regression in {name}")
                print(f"{name}  {frames} frames  {energy:.3f} J (modelled)")
    print(f"Verified {len(expected)} CSVs and {len(reference)} energy estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)
