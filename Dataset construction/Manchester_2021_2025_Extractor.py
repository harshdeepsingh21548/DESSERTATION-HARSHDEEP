"""Extract Manchester City Council Price Paid Data for 2021-2025.

Place this file beside pp-2021.csv, ..., pp-2025.csv and run:
    python extract_manchester_2021_2025.py

No third-party packages are needed. The official Price Paid yearly CSVs
have 16 fields and NO header row; this script supplies the field names.
"""

import csv
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
YEARS = range(2021, 2026)
TARGET_DISTRICT = "MANCHESTER"  # Local authority, not all Greater Manchester

COLUMNS = [
    "transaction_id", "price", "date_of_transfer", "postcode",
    "property_type", "old_new", "duration", "paon", "saon", "street",
    "locality", "town_city", "district", "county",
    "ppd_category_type", "record_status",
]

ALL_FILE = BASE_DIR / "Manchester_House_Prices_2021_2025.csv"
RESIDENTIAL_FILE = BASE_DIR / "Manchester_Residential_Sales_2021_2025.csv"
SUMMARY_FILE = BASE_DIR / "Manchester_2021_2025_Summary.csv"
# Stage outputs first and rename only after each file is fully written.
ALL_TEMP = BASE_DIR / "manchester_all_csv.inprogress"
RESIDENTIAL_TEMP = BASE_DIR / "manchester_residential_csv.inprogress"
SUMMARY_TEMP = BASE_DIR / "manchester_summary_csv.inprogress"


def is_residential_for_analysis(row):
    """Keep standard residential, market-price sales suitable for EPC linkage.

    PPD category A is a standard Price Paid Data entry. Category B
    includes additional transactions that may not reflect market value.
    Property type O covers other/non-standard properties and is excluded.
    """
    if row[4].strip().upper() not in {"D", "S", "T", "F"}:
        return False
    if row[14].strip().upper() != "A":
        return False
    if row[15].strip().upper() == "D":
        return False
    if not row[3].strip():  # postcode needed for matching to EPC
        return False
    try:
        return int(row[1]) > 0
    except ValueError:
        return False


def main():
    stats = []
    district_counts = Counter()
    category_counts = Counter()
    property_type_counts = Counter()
    all_ids = set()
    duplicate_ids = 0

    with ALL_TEMP.open("w", newline="", encoding="utf-8-sig") as raw_handle, \
         RESIDENTIAL_TEMP.open("w", newline="", encoding="utf-8-sig") as clean_handle:
        raw_writer = csv.writer(raw_handle)
        clean_writer = csv.writer(clean_handle)
        raw_writer.writerow(COLUMNS)
        clean_writer.writerow(COLUMNS)

        for year in YEARS:
            file = BASE_DIR / f"pp-{year}.csv"
            if not file.is_file():
                raise FileNotFoundError(f"Missing file: {file}")

            source_count = 0
            manchester_count = 0
            residential_count = 0
            excluded_date_count = 0
            missing_postcode_count = 0

            with file.open("r", newline="", encoding="utf-8-sig") as handle:
                for line_number, row in enumerate(csv.reader(handle), start=1):
                    if len(row) != len(COLUMNS):
                        raise ValueError(
                            f"{file.name} line {line_number}: expected 16 fields, got {len(row)}"
                        )
                    source_count += 1
                    if row[12].strip().upper() != TARGET_DISTRICT:
                        continue
                    # Safeguard against rows belonging to another year.
                    if row[2][:4] != str(year):
                        excluded_date_count += 1
                        continue

                    raw_writer.writerow(row)
                    manchester_count += 1
                    district_counts[row[12].strip().upper()] += 1
                    category_counts[row[14].strip().upper()] += 1
                    property_type_counts[row[4].strip().upper()] += 1
                    if not row[3].strip():
                        missing_postcode_count += 1
                    if row[0] in all_ids:
                        duplicate_ids += 1
                    all_ids.add(row[0])

                    if is_residential_for_analysis(row):
                        clean_writer.writerow(row)
                        residential_count += 1

            stats.append({
                "year": year,
                "records_in_source": source_count,
                "manchester_records": manchester_count,
                "standard_residential_records": residential_count,
                "manchester_missing_postcode": missing_postcode_count,
                "manchester_outside_year_skipped": excluded_date_count,
            })
            print(
                f"{year}: source {source_count:,} | Manchester {manchester_count:,} | "
                f"standard residential {residential_count:,}", flush=True
            )

    with SUMMARY_TEMP.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
        writer.writerow({k: sum(row[k] for row in stats)
                         if k != "year" else "TOTAL" for k in stats[0]})

    # Atomic renames: the final filenames appear only when complete.
    ALL_TEMP.replace(ALL_FILE)
    RESIDENTIAL_TEMP.replace(RESIDENTIAL_FILE)
    SUMMARY_TEMP.replace(SUMMARY_FILE)

    # Validate output counts and guard against incomplete/corrupted exports.
    for output_file, expected_rows in (
        (ALL_FILE, sum(s["manchester_records"] for s in stats)),
        (RESIDENTIAL_FILE, sum(s["standard_residential_records"] for s in stats)),
    ):
        with output_file.open("rb") as f:
            if any(b"\x00" in chunk for chunk in iter(lambda: f.read(1024 * 1024), b"")):
                raise RuntimeError(f"Unexpected NUL bytes in {output_file}")
        with output_file.open(newline="", encoding="utf-8-sig") as f:
            data_row_count = sum(1 for _ in csv.reader(f)) - 1
        if data_row_count != expected_rows:
            raise RuntimeError(
                f"{output_file}: expected {expected_rows} rows, got {data_row_count}"
            )

    print(f"Saved all Manchester records: {ALL_FILE}")
    print(f"Saved standard residential records: {RESIDENTIAL_FILE}")
    print(f"Saved annual summary: {SUMMARY_FILE}")
    print(f"Duplicate transaction IDs among Manchester rows: {duplicate_ids}")
    print(f"Manchester PPD category counts: {dict(category_counts)}")
    print(f"Manchester property type counts: {dict(property_type_counts)}")
    print("Note: keep the address-level files private; do not publish raw addresses on GitHub.")


if __name__ == "__main__":
    main()
