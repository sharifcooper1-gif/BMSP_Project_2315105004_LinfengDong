"""Download the fixed, non-paced MIT-BIH subset. Recheck cached files on every run."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCE = "https://physionet.org/files/mitdb/1.0.0/"
CHECKS = {line.split()[1]: line.split()[0] for line in
          (ROOT / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()}
RECORDS = sorted({f.split(".")[0] for f in CHECKS})
assert len(RECORDS) == 44 and len(CHECKS) == 132


def valid(path):
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == CHECKS[path.name]


def fetch(name):
    path = DATA / name
    if valid(path):
        return
    for attempt in range(4):
        try:
            with urlopen(SOURCE + name, timeout=55) as response:
                blob = response.read()
            if sha256(blob).hexdigest() != CHECKS[name]:
                raise ValueError("Checksum mismatch for " + name)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(blob)
            tmp.replace(path)
            return
        except (OSError, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Cannot retrieve {SOURCE}{name}") from exc
            time.sleep(2 ** attempt)


def prepare(offline=False):
    DATA.mkdir(exist_ok=True)
    if offline:
        missing = [n for n in CHECKS if not valid(DATA / n)]
        if missing:
            raise RuntimeError(f"Missing or invalid files: {missing}. Run python download.py online.")
    else:
        with ThreadPoolExecutor(max_workers=4) as workers:
            for i, _ in enumerate(workers.map(fetch, CHECKS), 1):
                if i % 12 == 0:
                    print(f"Verified {i}/{len(CHECKS)} files.", flush=True)
    print("Verified 44 records against the PhysioNet checksums.", flush=True)


if __name__ == "__main__":
    prepare()
