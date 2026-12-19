"""Download HM Land Registry Price Paid Data and build a bounded sample.

Source: HM Land Registry Price Paid Data (England and Wales), single-year
file ``pp-<year>.csv`` published at
http://prod.publicdata.landregistry.gov.uk.s3-website-eu-west-1.amazonaws.com/
Licence: Open Government Licence v3.0
(https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

The raw yearly file (~90-175 MB) is cached in ``data/raw/`` (git-ignored).
Only the columns needed for analysis are kept -- address-level fields
(postcode, PAON, SAON, street, locality) are dropped at ingest so no
address-level rows are ever written to the processed sample. The processed
sample is restricted to a defined, registration-lag-aware window
(January-September of the chosen year by default) and to standard
"Category A" transactions.

Usage:
    python src/download_data.py                 # 2026, Jan-Sep
    python src/download_data.py --year 2025 --end-month 12
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

BASE_URL = (
    "http://prod.publicdata.landregistry.gov.uk"
    ".s3-website-eu-west-1.amazonaws.com"
)

# Column order of the headerless Price Paid CSV, per HM Land Registry docs:
# https://www.gov.uk/guidance/about-the-price-paid-data
COLUMNS = [
    "transaction_id",
    "price",
    "date_of_transfer",
    "postcode",
    "property_type",  # D detached, S semi-detached, T terraced, F flat, O other
    "old_new",  # Y = newly built, N = established
    "duration",  # F freehold, L leasehold, U unknown
    "paon",
    "saon",
    "street",
    "locality",
    "town_city",
    "district",
    "county",
    "ppd_category_type",  # A = standard price paid, B = additional
    "record_status",  # A add, C change, D delete (monthly file)
]

KEEP = [
    "price",
    "date_of_transfer",
    "property_type",
    "old_new",
    "duration",
    "town_city",
    "district",
    "county",
    "ppd_category_type",
    "record_status",
]


def download(year: int) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_DIR / f"pp-{year}.csv"
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Raw file already cached: {dest} ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    url = f"{BASE_URL}/pp-{year}.csv"
    print(f"Downloading {url} ...")
    tmp = dest.with_suffix(".csv.part")
    # Chunked download with HTTP Range resume: the S3 endpoint occasionally
    # drops the connection mid-file, so retry from the bytes already saved.
    for attempt in range(1, 11):
        have = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = have + int(resp.headers.get("Content-Length", 0))
                mode = "ab" if have and resp.status == 206 else "wb"
                if mode == "wb":
                    have, total = 0, int(resp.headers.get("Content-Length", 0))
                with open(tmp, mode) as fh:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        fh.write(block)
            if total and tmp.stat().st_size >= total:
                break
            print(f"  attempt {attempt}: got {tmp.stat().st_size:,}/{total:,} bytes, resuming")
        except OSError as exc:
            print(f"  attempt {attempt} failed ({exc}), resuming")
    else:
        raise RuntimeError(f"Download of {url} incomplete after retries")
    tmp.rename(dest)
    print(f"Saved {dest} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def build_sample(raw_path: Path, year: int, end_month: int) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chunks = []
    total = 0
    for chunk in pd.read_csv(
        raw_path,
        header=None,
        names=COLUMNS,
        usecols=KEEP,
        chunksize=200_000,
        dtype={"price": "int64"},
        parse_dates=["date_of_transfer"],
    ):
        total += len(chunk)
        mask = (
            (chunk["date_of_transfer"].dt.year == year)
            & (chunk["date_of_transfer"].dt.month <= end_month)
            & (chunk["ppd_category_type"] == "A")
        )
        chunks.append(chunk.loc[mask])
    df = pd.concat(chunks, ignore_index=True)
    print(f"Rows in raw {year} file: {total:,}")
    print(
        f"Rows kept (Category A, Jan-{end_month:02d} {year} transfers): {len(df):,}"
    )
    print(
        "Transfer dates kept: "
        f"{df['date_of_transfer'].min().date()} to "
        f"{df['date_of_transfer'].max().date()}"
    )
    out = PROCESSED_DIR / f"transactions_{year}_jan_{end_month:02d}.csv.gz"
    df.to_csv(out, index=False)
    print(f"Wrote processed sample: {out} ({out.stat().st_size/1e6:.1f} MB)")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument(
        "--end-month",
        type=int,
        default=9,
        help="Last transfer month to keep (default 9: Jan-Sep, allowing "
        "for registration lag in the most recent months).",
    )
    args = parser.parse_args()
    raw = download(args.year)
    build_sample(raw, args.year, args.end_month)
    return 0


if __name__ == "__main__":
    sys.exit(main())
