# AI Accounting Pipeline Diagnosis Report

## 1. Setup Summary
- **Run Date (UTC):** `2026-12-17T11:26:19.000436+00:00`
- **Pinned Reference Date:** `2026-12-17`
- **Vision Model:** `qwen/qwen3.8-27b` (temperature `0.0`)
- **Text Model:** `openai/gpt-oss-120b` (temperature `0.0`)
- **Config Values:** `MAX_IMAGE_SIDE=1600`, `AUTO_POST_THRESHOLD=0.85`
- **Hardware / OS:** `Windows-11-10.0.26300-SP0`, Python `3.12.10`
- **Library Versions:** `groq==0.37.1`, `langgraph==installed`, `pydantic==2.12.5`, `sqlalchemy==2.0.49`, `rapidocr-onnxruntime==installed`
- **Sample Counts:** 7 total ({'unknown': 2, 'cheque': 1, 'invoice': 2, 'receipt': 2}); Sources: {'real': 2, 'synthetic': 5}
- **Infra/Config (Stage K) Separate Count:** 0 sample(s) excluded from classification/extraction error rates.

### Synthetic vs. Real Breakdown
| Source | Samples | Evaluated (Non-Infra) | Doc-Type Accuracy | Mean Field Accuracy |
|---|---:|---:|---:|---:|
| real | 2 | 2 | 0.0% | 0.0% |
| synthetic | 5 | 5 | 100.0% | 89.8% |

## 2. Overall Results Table (Current Pipeline)
| Document Type | Samples | Non-Infra (Evaluated) | Stage K (Infra/Config) | Doc-Type Accuracy | Mean Field Accuracy | Known Schema Gaps (`payment_status`) |
|---|---:|---:|---:|---:|---:|---:|
| cheque | 1 | 1 | 0 | 100.0% | 80.0% | 0 |
| invoice | 2 | 2 | 0 | 100.0% | 90.6% | 2 |
| receipt | 2 | 2 | 0 | 100.0% | 93.8% | 2 |
| unknown | 2 | 2 | 0 | 0.0% | 0.0% | 0 |

## 3. Failure Breakdown (Stages A–K)
### Counts by Primary Failure Stage per Document Type
| Document Type | A (INPUT) | B (PREPROCESSING) | C (CLASSIFICATION) | D (READING) | E (LAYOUT/STRUCTURE) | F (SCHEMA/PARSING) | G (HALLUCINATION) | H (LIMITS) | I (MAPPING) | J (VALIDATOR/GATE) | K (INFRA/CONFIG) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cheque | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| invoice | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| receipt | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| unknown | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Sample Failure Evidence
- `synthetic_preview__cheque__syn_cheque_005` (cheque): **[D READING]** RapidOCR read expected value for cheque_date, but VLM returned '2026-02-12'.
- `synthetic_preview__invoice__syn_invoice_001` (invoice): **[D READING]** Character/digit misread on igst: expected '0.00', predicted None.
- `synthetic_preview__invoice__syn_invoice_002` (invoice): **[D READING]** Character/digit misread on cgst: expected '0.00', predicted None.
- `synthetic_preview__receipt__syn_receipt_003` (receipt): **[D READING]** RapidOCR read expected value for total_tax, but VLM returned None.
- `synthetic_preview__receipt__syn_receipt_004` (receipt): **[D READING]** Character/digit misread on total_tax: expected '0.00', predicted None.

## 4. Experiment Results (E1–E8)
### E8 / Step 0.5 Model Capability Smoke Test
| Model ID | Accepts Images | Image JSON | Text JSON | Reasoning Mixed | Max Images | Image Latency (ms) | Text Latency (ms) | Error / Note |
|---|---|---|---|---|---:|---:|---:|---|
| `allam-2-7b` | False | False | True | False | 0 | 50 | 230 | Error code: 400 - {'error': {'message': 'messages[0].content must be a string', 'type': 'invalid_request_error |
| `canopylabs/orpheus-arabic-saudi` | False | False | False | False | 0 | 43 | 40 | Error code: 400 - {'error': {'message': 'The model `canopylabs/orpheus-arabic-saudi` requires terms acceptance |
| `canopylabs/orpheus-v1-english` | False | False | False | False | 0 | 37 | 38 | Error code: 400 - {'error': {'message': 'The model `canopylabs/orpheus-v1-english` requires terms acceptance.  |
| `meta-llama/llama-prompt-guard-2-22m` | False | False | False | False | 0 | 40 | 38 | Error code: 400 - {'error': {'message': 'This model does not support JSON output', 'type': 'invalid_request_er |
| `meta-llama/llama-prompt-guard-2-86m` | False | False | False | False | 0 | 36 | 39 | Error code: 400 - {'error': {'message': 'messages[0].content must be a string', 'type': 'invalid_request_error |
| `openai/gpt-oss-120b` | False | False | True | False | 0 | 36 | 611 | Error code: 400 - {'error': {'message': 'messages[0].content must be a string', 'type': 'invalid_request_error |
| `openai/gpt-oss-20b` | False | False | True | False | 0 | 36 | 300 | Error code: 400 - {'error': {'message': 'messages[0].content must be a string', 'type': 'invalid_request_error |
| `openai/gpt-oss-safeguard-20b` | False | False | True | False | 0 | 39 | 308 | Error code: 400 - {'error': {'message': 'messages[0].content must be a string', 'type': 'invalid_request_error |
| `qwen/qwen3.8-27b` | True | True | True | False | 3 | 362 | - | max_images stopped at 3: Error code: 400 - {'error': {'message': 'Too many images provided.  This model suppor |
| `whisper-large-v3` | False | False | False | False | 0 | 36 | 38 | Error code: 400 - {'error': {'message': 'The model `whisper-large-v3` does not support chat completions', 'typ |
| `whisper-large-v3-turbo` | False | False | False | False | 0 | 36 | 39 | Error code: 400 - {'error': {'message': 'The model `whisper-large-v3-turbo` does not support chat completions' |

### Ablation Comparison Table
| Experiment | Setting | Doc Type | Samples | Doc-Type Acc | Mean Field Acc | Schema Fails | API Errors | Total Tokens | Mean Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| BASELINE | current_pipeline | cheque | 1 | 100.0% | 80.0% | 0 | 0 | 2245 | 37455 |
| BASELINE | current_pipeline | invoice | 2 | 100.0% | 90.6% | 0 | 0 | 7257 | 39572 |
| BASELINE | current_pipeline | receipt | 2 | 100.0% | 93.8% | 0 | 0 | 7116 | 40860 |
| BASELINE | current_pipeline | unknown | 2 | 0.0% | 100.0% | 0 | 0 | 7100 | 19076 |

## 5. Top 5 Most Impactful Findings (Ranked)
1. **[D] READING** — explains `5` observed failure(s) across the evaluated samples.

## 6. Suspected Root Causes & Evidence
- **[PROVEN] Retired/Unavailable Model ID (`K` Infra/Config):** Earlier `.env` referenced `meta-llama/llama-4-scout-17b-16e-instruct` and `llama-3.3-70b-versatile`, which return Groq `404 model_not_found`. Live `models.list()` confirms only `qwen/qwen3.8-27b` supports image inputs on this key (max 3 images/request).
- **[PROVEN] Missing `payment_status` Schema Field:** `InvoiceOrReceipt` schema and `extract_invoice_v1.txt` do not include `payment_status` (`paid`/`unpaid`/`unknown`), causing consistent missing-field gaps relative to ground truth.
- **[PROVEN] Classifier Prompt Minimalism (`C`/`E`):** `classify_v1.txt` gives only raw class names with zero discriminative Indian layout criteria (cheque Pay/Bearer/IFSC vs receipt POS vs invoice GSTIN vs running-balance statement).
- **[OBSERVED / SAMPLE-DEPENDENT]:** Remaining root causes (`A–J`) depend on empirical field error patterns reported in Sections 2–4.

## 7. Bugs & Risks Noticed in Existing Code (Reported Only, Not Fixed)
1. **Bug — API Errors Stored as `doc_type='unknown'` (`app/agents/classifier.py`, `app/agents/graph.py`):** Catch blocks on `LLMValidationError`/`Exception` overwrite `document.doc_type = DocType.UNKNOWN` (`confidence = 0.000`). **Proposed fix:** record `status='failed'` / explicit `infra_error` flag instead of conflating API errors (`404`/`429`/timeout) with unreadable `unknown` document layouts.
2. **Bug — `ocr_agreement` Reports Invoice Field Names for Cheques & Fails on Handwritten OCR (`app/validators/cross_check.py:94-116`):** `evaluate_ocr_agreement()` appends hardcoded `'invoice_date'` and `'invoice_number'` into `checked` even when validating `Cheque` (`cheque_date`, `cheque_number`), causing `'OCR disagreement on: invoice_date, invoice_number'` on cheques (observed on `images__1.jpg`). **Proposed fix:** parameterize checked field names by `doc_type` (`cheque_date`/`cheque_number` for cheques), AND inspect RapidOCR line confidence on handwritten zones to report `'cross-check unavailable'` rather than `'fail'` when OCR legibility is low.
3. **Bug — `validate` Stage Conflates Check Failures with Execution Errors (`app/agents/graph.py:546`):** `_validate_node` writes `AgentEvent(node='validate', status='ok' if all_passed else 'error')`. **Proposed fix:** reserve `status='error'` for node/infrastructure exceptions and use a separate status (e.g. `'check_failed'` / `'validation_failed'`) when deterministic validators report `passed=False`.
4. **Finding — Mapper Direction & Ambiguity Handling vs. Spec Rules (`app/agents/mapper.py`, `app/prompts/map_accounting_v1.txt`, `app/agents/graph.py`):** In the end-to-end DB check, `map_accounting_v1.txt` mapped `images.jpg` (Cash Memo from *Azaan Enterprises* to *Haq Nawaz*) as `direction='received' / Sales Revenue` and `images__1.jpg` (SBI cheque to *Dilip Ranjan*) as `direction='sent' / Miscellaneous Expense`. Because `map_accounting_v1.txt` only receives extracted fields + COA + similar examples (without `organizations.name` / `organizations.gstin`, and `graph.py` has no check routing ambiguous buyer/seller invoices/receipts to review), the LLM guessed org role. Additionally, for cheques lacking upload `cheque_direction`, `mapper.py` still runs and picks `'sent'` before `confidence_gate` forces `needs_review`.
5. **Bug — `totals` Validator Ignores Per-Line `quantity * unit_price == amount` (`app/validators/accounting.py:40-53`):** `validate_totals` sums `line_items[i].amount` and compares `sum == subtotal` without checking each line's own arithmetic. On `images.jpg`, the *Salt* row had `quantity=1, unit_price=1.50, amount=4.50` (`sum(line_items)=129.00 != subtotal=126.00`), yet `validate_totals` did not pinpoint the inconsistent line item.
6. **Control Sample Protocol Note:** When labeling the 2 DB control samples, keep the SBI cheque `reference_date` pinned to `2015-02-15` in ground-truth metadata so `cheque_validity` evaluates cleanly without false stale-date failure.
7. **Risk — Unwired PII/Digit Scrubber:** `app/core/scrubber.py` was built and unit-tested, **and must be wired into main persistence** before saving `extractions.raw_llm_output`, `extractions.ocr_text`, `extractions.ocr_json`, and `agent_events.input_summary` / `output_summary`.
8. **Missing Field:** `payment_status` (`paid` / `unpaid` / `unknown`) is absent from `app/schemas/extraction.py` and `app/prompts/extract_invoice_v1.txt`.
9. **Image Token Limit Check:** Live `qwen/qwen3.8-27b` consumed ~`988–1,028` input tokens per single-page preprocessed image (`openai/gpt-oss-120b` used `369–543` output tokens including reasoning). Check actual Console RPM/RPD/TPM/TPD limits before running multi-variant sweeps.

## 8. Proposed Fix List (Ordered by Expected Gain vs. Effort)
1. **[High Gain / Low Effort]** Pin working active model IDs (`qwen/qwen3.8-27b` vision, `openai/gpt-oss-120b` text) and fail cleanly on `404`/`429` instead of marking `doc_type = 'unknown'`.
2. **[High Gain / Low Effort]** Wire `app/core/scrubber.py` into `extractor.py`, `classifier.py`, and `graph.py` before persisting `raw_llm_output`, `ocr_text`, `ocr_json`, and `agent_events`.
3. **[High Gain / Low Effort]** Add `payment_status` to `InvoiceOrReceipt` schema and `extract_invoice_v1.txt`.
4. **[Medium–High Gain / Low–Medium Effort]** Apply whichever prompt (`E4`), OCR-assist (`E5`), hybrid OCR-keyword classification (`E6`), tiling (`E3`), or resolution (`E2`) variants demonstrate verified net gains in Section 4.

## 9. Unresolved Items & Additional Data Needed
- Any `doc_type` with fewer than `8` labeled samples in `backend/diagnostics/samples/` reduces confidence in ablation deltas.
- Confirm whether OCR-keyword rules (`E6`) generalize beyond unseen bank/receipt templates once more diverse samples are collected.

## 10. Appendix: Per-Sample Summary Table
| Sample ID | File | Source | True Type | Predicted Type | Doc-Type Correct | Failed Fields | Primary Stage | Artifact Folder |
|---|---|---|---|---|---|---|---|---|
| `real__images` | `images.jpg` | real (ctrl) | unknown | receipt | False | None | PASS | `diagnostics\out\samples\real__images` |
| `real__images__1` | `images__1.jpg` | real (ctrl) | unknown | cheque | False | None | PASS | `diagnostics\out\samples\real__images__1` |
| `synthetic_preview__cheque__syn_cheque_005` | `syn_cheque_005.jpg` | synthetic | cheque | cheque | True | cheque_date, cheque_number | D (READING) | `diagnostics\out\samples\synthetic_preview__cheque__syn_cheque_005` |
| `synthetic_preview__invoice__syn_invoice_001` | `syn_invoice_001.jpg` | synthetic | invoice | invoice | True | igst | D (READING) | `diagnostics\out\samples\synthetic_preview__invoice__syn_invoice_001` |
| `synthetic_preview__invoice__syn_invoice_002` | `syn_invoice_002.jpg` | synthetic | invoice | invoice | True | cgst, sgst | D (READING) | `diagnostics\out\samples\synthetic_preview__invoice__syn_invoice_002` |
| `synthetic_preview__receipt__syn_receipt_003` | `syn_receipt_003.jpg` | synthetic | receipt | receipt | True | total_tax | D (READING) | `diagnostics\out\samples\synthetic_preview__receipt__syn_receipt_003` |
| `synthetic_preview__receipt__syn_receipt_004` | `syn_receipt_004.jpg` | synthetic | receipt | receipt | True | total_tax | D (READING) | `diagnostics\out\samples\synthetic_preview__receipt__syn_receipt_004` |

### Worst Failure Side-by-Side Composite Panels

- `diagnostics/out/worst_failures/01_synthetic_preview__cheque__syn_cheque_005.png`
- `diagnostics/out/worst_failures/02_synthetic_preview__invoice__syn_invoice_002.png`
- `diagnostics/out/worst_failures/03_synthetic_preview__invoice__syn_invoice_001.png`
- `diagnostics/out/worst_failures/04_synthetic_preview__receipt__syn_receipt_003.png`
- `diagnostics/out/worst_failures/05_synthetic_preview__receipt__syn_receipt_004.png`

### Exported Data Files
- Per-field CSV: `diagnostics/out/summary.csv`
- Experiments CSV: `diagnostics/out/experiments.csv`
