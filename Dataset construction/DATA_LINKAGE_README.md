# Dataset construction audit
This supplementary package preserves the original scripts and adds a reason-refined linkage script and aggregate outputs. It does not replace the existing analysis repository.

## Sources
- HM Land Registry Price Paid Data annual files, 2021–2025: https://www.gov.uk/government/statistical-data-sets/price-paid-data-yearly-file
- Domestic EPC data, Manchester, lodgements 2011–2025: https://get-energy-performance-data.communities.gov.uk/
- Original download period: 14–15 November 2026. The replacement 2021 Price Paid Data file was downloaded from HM Land Registry on 18 December 2026.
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
Use Python 3.9+. All required annual Price Paid Data files and the domestic EPC dataset have been validated and successfully processed. The complete extraction and linkage workflow reproduced 27,344 eligible residential sales and 24,704 matched transactions. SHA-256 verification confirmed that the regenerated research dataset is identical to the original linked dataset. Address-level files remain excluded from the public repository in accordance with applicable licensing and privacy requirements.

The audited linkage script distinguishes between the absence of a pre-sale EPC certificate and certificates outside the ten-year validity window without changing successful matches. The reproduced extraction summary, matching summary, raw file manifest and end-to-end verification report provide supporting evidence of dataset construction and reproducibility.
