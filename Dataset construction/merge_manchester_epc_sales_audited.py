#!/usr/bin/env python3
"""Merge Manchester 2021-2025 Price Paid sales with historical Domestic EPC records.

No external packages needed; runs on Python 3.9+.

Place this script in a folder with:
  Manchester_Residential_Sales_2021_2025(1).csv (or without '(1)')
  energy_certificates.csv (or the original UUID-named EPC CSV)

Run:
  python merge_manchester_epc_sales.py

Optionally specify custom input files:
  python merge_manchester_epc_sales.py --sales sales.csv --epc energy_certificates.csv

This is a CONSERVATIVE address-linkage pipeline, not a fuzzy-join pipeline.
Inspect unmatched records, the summary, and a manual sample before drawing conclusions.
"""

import argparse
import csv
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

YEARS = set(range(2021, 2026))
EPC_START = date(2011, 1, 1)
EPC_END = date(2025, 12, 31)

REPLACEMENTS = {
    "APARTMENT": "FLAT", "APT": "FLAT", "RD": "ROAD", "ST": "STREET",
    "AVE": "AVENUE", "AV": "AVENUE", "DR": "DRIVE", "CRES": "CRESCENT",
    "CT": "COURT", "PL": "PLACE", "GDNS": "GARDENS", "GDN": "GARDEN",
    "TER": "TERRACE",
}

REQUIRED_SALES = {
    "transaction_id", "price", "date_of_transfer", "postcode", "property_type",
    "old_new", "duration", "paon", "saon", "street", "locality", "district",
}
REQUIRED_EPC = {
    "certificate_number", "address1", "address2", "address3", "address",
    "postcode", "lodgement_date", "current_energy_rating",
    "current_energy_efficiency", "total_floor_area", "construction_age_band",
    "property_type", "built_form", "number_habitable_rooms", "uprn",
}

MODEL_COLUMNS = [
    "sale_price_gbp", "log_sale_price", "sale_year", "sale_month",
    "postcode_sector", "ppd_property_type", "ppd_tenure", "ppd_new_build",
    "epc_rating", "epc_score", "total_floor_area_sqm", "construction_age_band",
    "habitable_rooms", "epc_built_form", "epc_property_type",
    "epc_lodgement_year", "epc_age_at_sale_days",
]
PRIVATE_COLUMNS = [
    "transaction_id", "sale_date", "sale_price_gbp", "postcode",
    "saon", "paon", "street", "locality", "ppd_property_type",
    "ppd_tenure", "ppd_new_build", "certificate_number", "uprn",
    "epc_address", "epc_lodgement_date", "epc_inspection_date",
    "match_method", "epc_age_at_sale_days", "epc_rating", "epc_score",
    "total_floor_area_sqm", "construction_age_band", "habitable_rooms",
    "epc_built_form", "epc_property_type",
]


def normalize_postcode(value):
    return re.sub(r"\s+", "", (value or "").upper())


def canonical_address(value):
    """Normalize punctuation, word order and common abbreviations, but not house/flat units."""
    text = unicodedata.normalize("NFKD", value or "")
    text = text.encode("ascii", "ignore").decode("ascii").upper()
    tokens = re.findall(r"[A-Z0-9]+", text)
    tokens = [REPLACEMENTS.get(token, token) for token in tokens]
    return " ".join(sorted(tokens))


def sale_keys(row):
    """Exact normalized postcode + PAON/SAON/street, optionally including locality."""
    p = normalize_postcode(row["postcode"])
    primary = " ".join((row.get("saon", ""), row.get("paon", ""), row.get("street", "")))
    names = {canonical_address(primary)}
    if row.get("locality", "").strip():
        names.add(canonical_address(primary + " " + row["locality"]))
    return {(p, name) for name in names if name and p}


def epc_keys(row):
    p = normalize_postcode(row.get("postcode", ""))
    parts = []
    for field in ("address1", "address2", "address3"):
        value = (row.get(field) or "").strip()
        # Remove post-town-only components, not 'Manchester Road' etc.
        if value and canonical_address(value) not in {"MANCHESTER", "GREATER MANCHESTER"}:
            parts.append(value)
    names = {canonical_address(" ".join(parts)), canonical_address(row.get("address", ""))}
    return {(p, name) for name in names if p and name}


def parse_date(value):
    try:
        return date.fromisoformat((value or "")[:10])
    except (ValueError, TypeError):
        return None


def ten_years_prior(value):
    try:
        return value.replace(year=value.year - 10)
    except ValueError:  # 29 February
        return value.replace(year=value.year - 10, day=28)


def valid_types(ppd_type, epc_type):
    epc_type = (epc_type or "").strip().lower()
    if ppd_type == "F":
        return epc_type in {"flat", "maisonette"}
    if ppd_type in {"D", "S", "T"}:
        return epc_type in {"house", "bungalow"}
    return False


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_number(number):
    return "" if number is None else str(int(number) if number.is_integer() else number)


def postcode_sector(postcode):
    p = normalize_postcode(postcode)
    if len(p) < 5:
        return ""
    return p[:-3] + " " + p[-3]  # e.g., M20 6TU -> M20 6


def resolve_file(folder, supplied, preferred, needed):
    if supplied:
        candidate = Path(supplied).expanduser()
        if not candidate.is_absolute():
            candidate = folder / candidate
        if not candidate.is_file():
            raise FileNotFoundError("Input file not found: " + str(candidate))
        return candidate
    for name in preferred:
        candidate = folder / name
        if candidate.is_file():
            return candidate
    for candidate in sorted(folder.glob("*.csv")):
        with candidate.open("r", encoding="utf-8-sig", newline="") as handle:
            header = set(next(csv.reader(handle), []))
        if needed.issubset(header):
            return candidate
    raise FileNotFoundError("Could not find input CSV with columns: " + str(sorted(needed)))


def writer(path, fieldnames):
    handle = path.open("w", encoding="utf-8-sig", newline="")
    csv_writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
    csv_writer.writeheader()
    return handle, csv_writer


def main():
    parser = argparse.ArgumentParser(description="Manchester Price Paid + EPC merge (2021-2025 sales)")
    parser.add_argument("--sales", help="Manchester filtered sales CSV (relative to script folder)")
    parser.add_argument("--epc", help="Manchester Domestic EPC CSV (relative to script folder)")
    parser.add_argument("--output-dir", default="Manchester_Merged_Output", help="Output folder")
    args = parser.parse_args()

    folder = Path(__file__).resolve().parent
    sales_file = resolve_file(
        folder, args.sales,
        ["Manchester_Residential_Sales_2021_2025(1).csv", "Manchester_Residential_Sales_2021_2025.csv"],
        REQUIRED_SALES,
    )
    epc_file = resolve_file(
        folder, args.epc,
        ["energy_certificates.csv", "82eeb50e-caee-4614-974d-9bf136f4a157.csv"],
        REQUIRED_EPC,
    )
    output = folder / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    print("Sales:", sales_file.name)
    print("EPC:  ", epc_file.name)

    with sales_file.open("r", encoding="utf-8-sig", newline="") as handle:
        sales_reader = csv.DictReader(handle)
        if not REQUIRED_SALES.issubset(set(sales_reader.fieldnames or [])):
            raise ValueError("Sales CSV is missing required columns")
        sales = []
        for row in sales_reader:
            d = parse_date(row["date_of_transfer"])
            price = numeric(row["price"])
            if (d is None or d.year not in YEARS or not price or price <= 0 or
                    (row.get("district") or "").strip().upper() != "MANCHESTER" or
                    not normalize_postcode(row["postcode"])):
                continue
            row["_sale_date"] = d
            row["_price"] = price
            sales.append(row)
    if not sales:
        raise ValueError("No Manchester residential sales found in the input!")
    wanted_postcodes = {normalize_postcode(row["postcode"]) for row in sales}
    print("Manchester sales in 2021-2025:", len(sales))

    # Stream the large EPC file; keep only EPCs from postcodes in the sales data.
    by_address = defaultdict(list)
    epc_counts = Counter()
    with epc_file.open("r", encoding="utf-8-sig", newline="") as handle:
        epc_reader = csv.DictReader(handle)
        if not REQUIRED_EPC.issubset(set(epc_reader.fieldnames or [])):
            raise ValueError("EPC CSV is missing required columns")
        for row in epc_reader:
            epc_counts["total_rows"] += 1
            if normalize_postcode(row.get("postcode")) not in wanted_postcodes:
                continue
            # EPC user download was filtered to Manchester. Double-check if column is present.
            if (row.get("local_authority_label") and
                    row["local_authority_label"].strip().upper() != "MANCHESTER"):
                continue
            lodged = parse_date(row.get("lodgement_date"))
            if lodged is None or not (EPC_START <= lodged <= EPC_END):
                continue
            keys = epc_keys(row)
            if not keys:
                continue
            row["_lodged"] = lodged
            epc_counts["eligible_epc_rows"] += 1
            for key in keys:
                by_address[key].append(row)
    print("EPC rows available at sales postcodes:", epc_counts["eligible_epc_rows"])

    model_path = output / "Manchester_Final_Research_Dataset_2021_2025.csv"
    private_path = output / "Manchester_Matched_Audit_PRIVATE.csv"
    unmatched_path = output / "Manchester_Unmatched_Review_PRIVATE.csv"
    sample_path = output / "Manchester_100_Manual_Checks_PRIVATE.csv"
    summary_path = output / "Manchester_Match_Summary.csv"

    model_handle, model_csv = writer(model_path, MODEL_COLUMNS)
    private_handle, private_csv = writer(private_path, PRIVATE_COLUMNS)
    unmatched_handle, unmatched_csv = writer(
        unmatched_path,
        ["transaction_id", "sale_date", "postcode", "saon", "paon", "street", "locality", "reason"],
    )
    totals = Counter()
    per_year = defaultdict(Counter)
    sample = []
    try:
        for sale in sales:
            sale_year = sale["_sale_date"].year
            totals["sales_total"] += 1
            per_year[sale_year]["sales"] += 1
            candidates = {}
            for key in sale_keys(sale):
                for epc in by_address.get(key, []):
                    candidates[epc.get("certificate_number", "")] = epc
            earliest = ten_years_prior(sale["_sale_date"])
            valid = [epc for epc in candidates.values()
                     if earliest <= epc["_lodged"] <= sale["_sale_date"]]
            reason = ""
            if not candidates:
                reason = "no_exact_postcode_address_match"
            elif not valid:
                pre_sale_candidates = [epc for epc in candidates.values()
                                       if epc["_lodged"] <= sale["_sale_date"]]
                if not pre_sale_candidates:
                    reason = "no_pre_sale_certificate"
                else:
                    reason = "certificate_outside_10_year_window"
            else:
                newest_date = max(epc["_lodged"] for epc in valid)
                latest = [epc for epc in valid if epc["_lodged"] == newest_date]
                uprns = {epc.get("uprn", "").strip() for epc in latest}
                uprns.discard("")
                uprns.discard("N/A")
                if len(uprns) > 1:
                    reason = "ambiguous_multiple_uprns_same_latest_day"
                else:
                    chosen = max(latest, key=lambda item: (
                        item.get("lodgement_datetime", ""), item.get("certificate_number", "")))
                    if not valid_types(sale.get("property_type"), chosen.get("property_type")):
                        reason = "sale_epc_property_type_mismatch"
            if reason:
                totals[reason] += 1
                per_year[sale_year]["unmatched"] += 1
                unmatched_csv.writerow({
                    "transaction_id": sale["transaction_id"],
                    "sale_date": sale["_sale_date"].isoformat(),
                    "postcode": sale["postcode"],
                    "saon": sale["saon"], "paon": sale["paon"],
                    "street": sale["street"], "locality": sale["locality"],
                    "reason": reason,
                })
                continue

            totals["matched_valid_epc"] += 1
            per_year[sale_year]["matched"] += 1
            age_days = (sale["_sale_date"] - chosen["_lodged"]).days
            score = numeric(chosen.get("current_energy_efficiency"))
            area = numeric(chosen.get("total_floor_area"))
            rooms = numeric(chosen.get("number_habitable_rooms"))
            rating = (chosen.get("current_energy_rating") or "").strip().upper()
            model_row = {
                "sale_price_gbp": format_number(sale["_price"]),
                "log_sale_price": f"{math.log(sale['_price']):.8f}",
                "sale_year": sale_year,
                "sale_month": sale["_sale_date"].month,
                "postcode_sector": postcode_sector(sale["postcode"]),
                "ppd_property_type": sale.get("property_type", ""),
                "ppd_tenure": sale.get("duration", ""),
                "ppd_new_build": sale.get("old_new", ""),
                "epc_rating": rating,
                "epc_score": format_number(score),
                "total_floor_area_sqm": format_number(area),
                "construction_age_band": chosen.get("construction_age_band") or "Unknown",
                "habitable_rooms": format_number(rooms),
                "epc_built_form": chosen.get("built_form") or "Unknown",
                "epc_property_type": chosen.get("property_type") or "Unknown",
                "epc_lodgement_year": chosen["_lodged"].year,
                "epc_age_at_sale_days": age_days,
            }
            private_row = {
                "transaction_id": sale["transaction_id"],
                "sale_date": sale["_sale_date"].isoformat(),
                "sale_price_gbp": format_number(sale["_price"]),
                "postcode": sale["postcode"],
                "saon": sale["saon"], "paon": sale["paon"],
                "street": sale["street"], "locality": sale["locality"],
                "ppd_property_type": sale["property_type"],
                "ppd_tenure": sale["duration"],
                "ppd_new_build": sale["old_new"],
                "certificate_number": chosen.get("certificate_number", ""),
                "uprn": chosen.get("uprn", ""),
                "epc_address": chosen.get("address", ""),
                "epc_lodgement_date": chosen["_lodged"].isoformat(),
                "epc_inspection_date": chosen.get("inspection_date", ""),
                "match_method": "postcode_plus_normalized_exact_address",
                "epc_age_at_sale_days": age_days,
                "epc_rating": rating,
                "epc_score": format_number(score),
                "total_floor_area_sqm": format_number(area),
                "construction_age_band": model_row["construction_age_band"],
                "habitable_rooms": model_row["habitable_rooms"],
                "epc_built_form": model_row["epc_built_form"],
                "epc_property_type": model_row["epc_property_type"],
            }
            private_csv.writerow(private_row)
            sample.append(private_row)
            if rating not in set("ABCDEFG") or score is None or score <= 0 or area is None or area <= 0:
                totals["missing_core_epc_variables"] += 1
                per_year[sale_year]["incomplete"] += 1
                continue
            model_csv.writerow(model_row)
            totals["model_rows"] += 1
            per_year[sale_year]["model_rows"] += 1
    finally:
        model_handle.close()
        private_handle.close()
        unmatched_handle.close()

    sample_handle, sample_csv = writer(sample_path, PRIVATE_COLUMNS)
    rng = random.Random(2026)
    for row in rng.sample(sample, min(len(sample), 100)):
        sample_csv.writerow(row)
    sample_handle.close()

    with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
        sw = csv.writer(handle)
        sw.writerow(["Metric", "Value"])
        sw.writerow(["Source", "HM Land Registry Price Paid Data + Domestic EPC"])
        sw.writerow(["Area", "Manchester local authority (not Greater Manchester)"])
        sw.writerow(["Sales dates", "2021-01-01 to 2025-12-31"])
        sw.writerow(["EPC lodgement dates", "2011-01-01 to 2025-12-31"])
        sw.writerow(["Match criteria", "Same postcode + exact normalized property address"])
        sw.writerow(["EPC selection", "Latest lodged on/before sale, up to 10 calendar years old"])
        sw.writerow(["EPC rows in source", epc_counts["total_rows"]])
        sw.writerow(["EPC rows at sales postcodes, date-filtered", epc_counts["eligible_epc_rows"]])
        for key in ("sales_total", "matched_valid_epc", "model_rows",
                    "no_exact_postcode_address_match", "no_pre_sale_certificate", "certificate_outside_10_year_window",
                    "ambiguous_multiple_uprns_same_latest_day", "sale_epc_property_type_mismatch",
                    "missing_core_epc_variables"):
            sw.writerow([key, totals[key]])
        sw.writerow(["matching_rate_percent", f"{100 * totals['matched_valid_epc'] / totals['sales_total']:.2f}"])
        sw.writerow([])
        sw.writerow(["year", "sales", "matched", "model_rows", "unmatched", "incomplete"])
        for year in sorted(YEARS):
            y = per_year[year]
            sw.writerow([year, y["sales"], y["matched"], y["model_rows"], y["unmatched"], y["incomplete"]])

    print("\nDONE")
    print("Total sales:", totals["sales_total"])
    print("Address + time + property-type matched:", totals["matched_valid_epc"])
    print("Final research model rows:", totals["model_rows"])
    print("Match rate: {:.2f}%".format(100 * totals["matched_valid_epc"] / totals["sales_total"]))
    print("Final analysis CSV:", model_path)
    print("Private audit CSV:", private_path)
    print("Unmatched review:", unmatched_path)
    print("Manual check sample:", sample_path)
    print("Summary:", summary_path)
    print("IMPORTANT: do not post *_PRIVATE.csv files publicly; they contain addresses/UPRNs.")


if __name__ == "__main__":
    main()
