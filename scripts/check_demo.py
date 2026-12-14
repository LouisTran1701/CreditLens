"""Check an API or Vercel proxy using only bundled fictional records."""

import csv
import json
from argparse import ArgumentParser
from math import isclose
from time import perf_counter
from urllib.request import Request, urlopen

from src.config import BASE_DIR
from src.schema import FEATURES

SNAPSHOTS = BASE_DIR / "frontend/src/generated"


def check(origin: str):
    def request(path, body=None):
        start = perf_counter()
        req = Request(
            f"{origin.rstrip('/')}/api/{path}",
            data=json.dumps(body).encode() if body else None,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        with urlopen(req, timeout=120) as response:
            payload = json.load(response)
            if body and response.headers.get("Cache-Control") != "no-store":
                raise ValueError("Prediction response is cacheable")
        print(f"{path}   {perf_counter() - start:.3f}s")
        return payload

    demo = json.loads((SNAPSHOTS / "demo.json").read_text())
    portfolio = json.loads((SNAPSHOTS / "portfolio.json").read_text())
    if not request("health").get("ready") or request("model/info") != demo["info"]:
        raise ValueError("Model is unavailable or out of sync with the frontend")
    print("Model", demo["info"]["version"])
    with (BASE_DIR / "examples/synthetic/predict.csv").open(newline="") as source:
        loans = [
            {k: float(row[k]) if row[k] else None for k in FEATURES}
            for row in csv.DictReader(source)
        ]
    for n in [1, 250, 5000]:
        output = (
            request("predict", demo["presets"][0])
            if n == 1
            else request("predict/batch", {"loans": loans * (n // 250)})
        )
        if any(output[k] != demo["info"][k] for k in ("version", "threshold")):
            raise ValueError("Prediction metadata mismatch")
        rows = [output] if n == 1 else output["results"]
        expected = demo["results"][:1] if n == 1 else portfolio["results"] * (n // 250)
        if len(rows) != n:
            raise ValueError("Incorrect response length")
        for actual, saved in zip(rows, expected, strict=True):
            if actual["label"] != saved["label"] or not isclose(
                actual["score"], saved["score"], rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError("Prediction mismatch")
        print(f"{n:,} predictions match")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("origin", help="Service origin without /api")
    check(parser.parse_args().origin)
