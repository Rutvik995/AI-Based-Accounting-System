# Diagnostic Samples Directory

Place anonymised/synthetic images or PDFs (<= 15 MB) with a matching `<same_filename>.json` ground-truth file in the corresponding subfolder:

- `cheque/`
- `receipt/`
- `invoice/`
- `statement/`
- `expense_list/`

## Ground-Truth JSON Format

```json
{
  "doc_type": "cheque | receipt | invoice | bank_statement | expense_list",
  "reference_date": "2026-12-17",
  "actual_outcome_note": "optional description of what failed in UI",
  "fields": {
    "payee_name": "PaperMart India",
    "amount_in_figures": "25450.00",
    "amount_in_words": "Twenty Five Thousand Four Hundred Fifty Only",
    "cheque_date": "2026-12-01",
    "bank_name": "HDFC Bank",
    "ifsc": "HDFC0000123",
    "cheque_number": "445566"
  }
}
```

Wait for at least 5–8 labeled samples per document type (including 2–3 working controls per type) before running the full experiment sweep:

```powershell
cd backend
py -3.12 -m diagnostics.run --samples diagnostics/samples --out diagnostics/out
```
