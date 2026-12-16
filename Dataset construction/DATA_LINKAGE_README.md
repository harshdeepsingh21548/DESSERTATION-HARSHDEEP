# Dataset construction audit
This supplementary package preserves the original scripts and adds a reason-refined linkage script and aggregate outputs. It does not replace the existing analysis repository.

## Sources
- HM Land Registry Price Paid Data annual files, 2021–2025: https://www.gov.uk/government/statistical-data-sets/price-paid-data-yearly-file
- Domestic EPC data, Manchester, lodgements 2011–2025: https://get-energy-performance-data.communities.gov.uk/
- Download period: 14–15 November 2026, researcher-reported; individual timestamps and receipts not independently verified.
- PPD: https://www.gov.uk/guidance/about-the-price-paid-data
- EPC licensing: https://get-energy-performance-data.communities.gov.uk/guidance/licensing-restrictions
- Contains HM Land Registry data © Crown copyright and database right 2021. This data is licensed under the Open Government Licence v3.0.
- EPC non-address fields: OGL v3.0. Address/postcode fields have additional Ordnance Survey and Royal Mail restrictions. Review source terms and applicable notices before sharing restricted files.

## Reproduction
Place the five original annual PPD CSVs beside the extraction script. Run:
```
python Manchester_2021_2025_Extractor.py
python merge_manchester_epc_sales_audited.py --sales Manchester_Residential_Sales_2021_2025.csv --epc 82eeb50e-caee-4614-974d-9bf136f4a157.csv --output-dir audit_output
```
Use Python 3.9+. The linkage run has been reproduced from the existing filtered sales and original EPC. Raw extraction currently fails on the incomplete uploaded 2021 file. Recover the complete original file and rerun before claiming end-to-end reproduction. The original scripts produce address-level files; keep them out of the public repository unless licensing and privacy requirements are satisfied.

The audited version splits the original combined temporal rejection reason into two without changing successful matches. Compare the generated model CSV hash to the existing analytical input and inspect aggregate summary. `historical_extraction_summary.csv` is the supplied historical log, not a newly reproduced result. `raw_file_manifest.csv` documents currently supplied snapshots, not contemporaneous download receipts.
