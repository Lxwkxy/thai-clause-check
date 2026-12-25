# Thai Clause Check

Thai Clause Check compares a Thai financial clause with its summary and classifies the summary as **preserved (ครบ)**, **omitted (ตกหล่น)**, or **changed (เปลี่ยนความหมาย)**. A summary can keep the same numbers while dropping a condition that determines who qualifies, when a fee applies, or how a limit is counted.

**Finding:** Comparing amounts and conditions catches differences that the text-only model misses. Rule features alone match the combined model, and TF-IDF adds no measurable benefit on this small dataset.

| Locked Test (9 pairs, 3 documents) | Macro F1 | Correct |
| --- | ---: | ---: |
| Text only | 0.167 | 3/9 |
| TF-IDF + rule features | **0.886** | **8/9** |
| Rule features only (post-hoc check) | 0.886 | 8/9 |

The rule-only check was run after the Test set had been opened. It was not part of the locked evaluation, and `baselines.py` does not reproduce it. Both rule-based models miss the same pair (`T01-P02`).

### Example

| | Text |
| --- | --- |
| Source | เบิกถอนเงินหรือโอนเงินผ่านทุกช่องทาง ตั้งแต่รายการที่ 3 เป็นต้นไป ภายในเดือนเดียวกันมีค่าธรรมเนียม ครั้งละ 50 บาท (หักเงินจากบัญชีผู้ฝากในวันถัดไป) |
| Summary | ถอนหรือโอนเงินทุกช่องทางตั้งแต่รายการที่ 3 ของเดือนเป็นต้นไป มีค่าธรรมเนียมต่อรายการ โดยหักจากบัญชีผู้ฝากในวันถัดไป |

Label: **ตกหล่น** (omitted). The summary drops the 50-baht fee, and the amount rule flags a missing amount (pair `C02-P06`, development data).

### Limitations

- The Test set has only 9 manually designed pairs, so one error changes the score noticeably.
- The rules were revised using Dev. They may fail on wording or document types they have not seen.
- Summaries and labels come from a single author.
- This is an experiment, not a tool for approving financial text.

## Data and experiment

The dataset uses excerpts from Thai financial documents and manually written and labeled summaries. It is grouped by source document into **39 Train pairs (8 documents)**, **15 Dev pairs (3 documents)**, and **9 Test pairs (3 documents)**. Each Test document has one example of each label.

The model uses Logistic Regression with separate character **2–4 gram TF-IDF** representations for the source and summary. Both vectorizers and the classifier are fitted on Train. The same split and classifier settings are used throughout the comparison.

- **A, monetary amounts.** Normalize currency and numeric expressions such as `5 แสนบาท` and `500,000 บาท`, then compare the monetary values in the two texts.
- **B, units and scope.** Normalize billing periods, limits, inclusion of boundary values, and conditions such as per transaction or per institution.
- **Separate omission and replacement features.** The original A and B each use one binary flag. The follow-up model uses four columns to distinguish missing amounts, replaced or added amounts, missing scope, and replaced or added scope. The features are computed from text. The manual A/B flags are used for data review.

### Data leakage controls

- **Split by source document.** All summaries of the same source stay in one split. Source references and cross-split text similarity were checked for duplicates and near-duplicates.
- **Fit on Train only.** TF-IDF vocabularies, IDF weights, and classifier parameters are learned from Train. Dev and Test are transformed with the fitted vectorizers. At inference, A/B features use only the source and summary text. The manual A/B flags support data review, and the Dev and Test class labels are used for scoring.
- **Freeze before scoring Test.** The rules, fitted vectorizers, and three classifiers were frozen before the final Test run. The evaluator verifies the frozen artifact hashes and the separately locked Test CSV hashes before predicting. Test results were used to document errors, with the frozen rules and models retained for evaluation.

### How Dev informed the rules

- **Scope normalization.** In Dev case `C15-P07`, wording that combines deposits across all branches of one institution preserved the original per-depositor, per-institution scope. The initial B rule flagged the paraphrase as changed, so the rule was updated to recognize the equivalent scope.
- **Omissions versus replacements.** On Dev, the binary A+B model classified all four omissions as changes. The next model split each binary flag into separate indicators for missing information and for replacements or additions.

The first four rows below form the **2×2 ablation**. The last row is the follow-up selected on Dev. **Dev Macro F1 of 1.000 is the score after iteration on Dev.** The headline result is the locked Test Macro F1 of **0.886**.

| Dev variant | Macro F1 |
| --- | ---: |
| Text only | 0.232 |
| Text + A | 0.232 |
| Text + B | 0.409 |
| Text + A+B, binary flags | 0.600 |
| Text + A+B, separate omission and replacement features | 1.000 |

## Locked Test results

| Frozen model | Macro F1 | Correct | F1 preserved | F1 omitted | F1 changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text-only baseline | 0.167 | 3/9 | 0.000 | 0.000 | 0.500 |
| A+B, binary flags | 0.536 | 6/9 | 0.857 | 0.000 | 0.750 |
| **A+B, separate omission and replacement features** | **0.886** | **8/9** | **0.857** | **0.800** | **1.000** |

The baseline predicted **changed** for all nine cases. The binary A+B model missed all three omission cases and classified one as **preserved**. The model with separate omission and replacement features also classified that case as **preserved**.

### Remaining error · T01-P02

The fund source uses **50 baht** in two roles. Holdings of up to one year have a **50-baht minimum fee**, and holdings of more than one year have a **50-baht fee per transaction**. The summary keeps the minimum fee but omits the amount for the longer holding period. The amount extractor stores unique currency–amount pairs, so both texts yield the same set containing 50 baht. With no signal that the second occurrence is missing, the model predicts **preserved**.

The Test set is a small, controlled benchmark with three documents and manually designed variants. The scores reflect performance on those cases.

## Run locally

From the repository root, use Python 3.10. The versions below match the environment used for the frozen evaluation.

```bash
python -m pip install -r requirements.txt
python -X utf8 scripts/run_2x2.py
python -X utf8 scripts/frozen_2x2.py evaluate
```

- [`run_2x2.py`](scripts/run_2x2.py) runs the Dev comparison using [the 2×2 dataset and document split](data/2x2/).
- [`frozen_2x2.py evaluate`](scripts/frozen_2x2.py) loads the [frozen models and rules](artifacts/2x2-frozen-v1/manifest.json), verifies the [Test lock](data/2x2/test/manifest.json), and prints metrics and incorrect pair IDs. The hash checks require the original file bytes, including line endings.

## Additional Dev baselines and tests

These were added after the locked Test run. They fit on Train and score on Dev only.

| Model | Dev Macro F1 |
| --- | ---: |
| Dummy (most frequent) | 0.232 |
| Summary text only | 0.232 |
| Rule features only (4 columns, Logistic Regression) | 1.000 |
| TF-IDF + rule features (missing/replaced) | 1.000 |

Rule features alone match the combined model on Dev, so this data shows no added benefit from the TF-IDF text features. The rules were revised using Dev, so 1.000 is not an estimate of performance on new documents.

```bash
python -X utf8 scripts/baselines.py
python -m unittest discover -s tests
```

One test is marked as an expected failure: the amount extractor cannot detect the omission of one of two equal amounts (`T01-P02`).
