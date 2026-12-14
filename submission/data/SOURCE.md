# Original dataset

[BTK Datathon 2026 on Kaggle](https://www.kaggle.com/competitions/datathon-2026)

[Exact source snapshot on GitHub](https://github.com/enginakts/Datahon-2026/tree/97c132603557eb487d059fc43aa2cd1230bde4c5)

All three files match the Git blobs in that snapshot. Each training and test row represents one student. The target is career_success_score. Test rows have no target. The original two-row sample_submission.csv illustrates the expected column layout only. Its example values are not observations or model predictions.

| Original file | SHA-256 |
|---|---|
| [sample_submission.csv](raw/sample_submission.csv) | `6b8c40a6d6467803cf29789166a997dc1812b3c8e613ae96f9971f9e21c61625` |
| [test_x.csv](raw/test_x.csv) | `164ae82b4ba1961049c041667e2c41c20535ea765c6c6fda3326a8ad84dcf1e8` |
| [train.csv](raw/train.csv) | `16bda82cf43f465332ddf2d0c276042beed8f31f7736fe25329d776f28d70a4a` |

## Processed files

The two tables in results/03_preprocessing contain 10,000 rows each. They preserve ID order, the original Turkish feedback and the training scores. The 69 predictors include derived fields and missing indicators. The exports precede scaling and vectorization. Cross-validation starts from the raw files to keep imputation, scaling and text selection specific to each training fold.
