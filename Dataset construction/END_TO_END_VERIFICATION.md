# End-to-end verification report

## Verification date and scope

19 December 2026 (PKT). This is a fresh, recorded execution of the original extraction script and revised audited linkage script, not a reconstructed console log from the 18 December run. All five annual Price Paid files and the domestic EPC extract were recovered from the previously supplied research files. Each raw file SHA-256 and byte count matches the manifest generated on 18 December. The researcher confirmed that the replacement 2021 Price Paid Data file was downloaded directly from the official HM Land Registry website on 18 December 2026.

## Commands

```text
python Manchester_2021_2025_Extractor.py
python merge_manchester_epc_sales_audited.py --sales Manchester_Residential_Sales_2021_2025.csv --epc 82eeb50e-caee-4614-974d-9bf136f4a157.csv --output-dir audit_output
```

The raw files must be placed alongside the scripts; the supplied pp-2021(1).csv is used under the filename pp-2021.csv. See execution_log.txt for actual stdout/stderr and the commands executed with Python 3.12.16.

## Results

| Metric | Historical result | Fresh result |
|---|---:|---:|
| Annual Price Paid source rows | 5,145,851 | 5,145,851 |
| Manchester district transactions | 38,459 | 38,459 |
| Eligible residential sales | 27,344 | 27,344 |
| EPC source rows | 271,252 | 271,252 |
| Linked research rows | 24,704 | 24,704 |
| Unmatched sales | 2,640 | 2,640 |
| Linkage rate | 90.35% | 90.35% |

Unmatched breakdown: 1,793 address/postcode mismatch; 277 no pre-sale certificate; 340 outside the ten-year window; 230 property-type mismatch. The audited script separates the two temporal rejection categories without changing successful matches.

## SHA-256 comparison

| Output | Historical SHA-256 | Fresh SHA-256 | Result |
|---|---|---|---|
| Annual extraction summary | `3963602b20f473e5e6608e441bf78d5469aeb4b91ad84abb83ddbe3c85a4b7be` | `3963602b20f473e5e6608e441bf78d5469aeb4b91ad84abb83ddbe3c85a4b7be` | Identical |
| Filtered Manchester residential sales | `f08f921813f87935db80dc0f8539226e8c95946feee7e933bce9aaf38be685c2` | `f08f921813f87935db80dc0f8539226e8c95946feee7e933bce9aaf38be685c2` | Identical |
| Linked research dataset | `a773f2f671627edf142d6f938016cd27d6b154eeb93b8fa6d545f65e81537250` | `a773f2f671627edf142d6f938016cd27d6b154eeb93b8fa6d545f65e81537250` | Identical |

## Evidence files

- Manchester_2021_2025_Summary.csv: aggregate annual extraction results.
- Manchester_Match_Summary.csv: aggregate linkage results and reasons for non-matches.
- raw_file_manifest.csv: independently counted data rows (excluding the EPC header), file sizes, SHA-256 hashes and source notes for all six input files.
- execution_log.txt: recorded console output of the 19 December fresh run.

The evidence package contains aggregate results only, without private addresses, UPRNs or transaction-level audit files. The verification covers dataset construction up to the 24,704-row linked dataset. Downstream data cleaning and statistical modelling were not rerun in this verification.
