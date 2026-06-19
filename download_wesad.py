#!/usr/bin/env python3
"""
download_wesad.py
=================
Helper to obtain the **real** WESAD dataset and unpack it into ``data/WESAD/``
so the pipeline runs on real subjects with no code changes.

Important reality check
-----------------------
UCI (https://archive.ics.uci.edu/dataset/465/wesad) no longer hosts the data
directly — its "download" is a tiny pointer zip whose only content is a text
file linking to the authors' university file share:

    https://uni-siegen.sciebo.de/s/pYjSgfOVs6Ntahr/download   (~2.1 GB)

That sciebo (ownCloud) link is JavaScript-gated and, at times, rate/limit
protected, so a plain ``curl``/``requests`` GET returns the HTML landing page
rather than the zip. The most reliable path is a manual browser download.

Manual steps (recommended)
--------------------------
1. Open the sciebo link in a browser and download ``WESAD.zip`` (~2.1 GB).
2. Unzip so the layout becomes::

       data/WESAD/S2/S2.pkl
       data/WESAD/S3/S3.pkl
       ...  (S2-S17, no S1/S12)

3. Run ``python run_pipeline.py`` — everything else is identical.

This script will *attempt* an automated download (best effort) and fall back to
printing the manual instructions if the share is gated.
"""
from __future__ import annotations
import io
import sys
import zipfile
from pathlib import Path

import urllib.request

SCIEBO = "https://uni-siegen.sciebo.de/s/pYjSgfOVs6Ntahr/download"
DEST = Path(__file__).resolve().parent / "data" / "WESAD"


def try_download() -> bool:
    DEST.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(SCIEBO, headers={"User-Agent": "Mozilla/5.0"})
    try:
        print(f"Attempting automated download from {SCIEBO} ...")
        with urllib.request.urlopen(req, timeout=60) as resp:
            head = resp.read(64)
            if head[:2] != b"PK":
                print("Server did not return a zip (the share is JS/limit-gated).")
                return False
            data = head + resp.read()
        print(f"Downloaded {len(data)/1e6:.0f} MB; extracting ...")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(DEST.parent)        # zip contains a top-level WESAD/ dir
        print(f"Extracted to {DEST}")
        return True
    except Exception as e:
        print(f"Automated download failed: {e}")
        return False


def manual_instructions():
    print(__doc__)


if __name__ == "__main__":
    ok = try_download()
    if not ok:
        print("\n--- Falling back to manual instructions ---")
        manual_instructions()
        sys.exit(1)
