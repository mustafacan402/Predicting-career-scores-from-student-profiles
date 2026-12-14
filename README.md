# Predicting career scores from student profiles

How much does preprocessing improve predictions of a student's career score? We used academic records, technical skills, work experience and mentor feedback from **BTK Datathon 2026** to predict a score from 0 to 100. Both experiments used Ridge regression and the same five validation folds.

**Full preprocessing reduced mean absolute error in every fold.** The average improvement was modest, from 7.061 to 6.977 points. The model still overestimated scores for many students in the lowest score range.

[Analysis notebook](career_score.ipynb) · [21-slide presentation](submission/presentation/Career_Scores_EN.pptx) · [Project report](reports/project-review.md) · [Complete project ZIP](English/Career_Score_Complete_EN.zip)

## Results

| Preprocessing | MAE (points) | RMSE (points) | MSE (points²) | R² |
|---|---:|---:|---:|---:|
| Minimal | 7.061 | 9.360 | 87.642 | 0.620 |
| Full | **6.977** | **9.282** | **86.202** | **0.626** |

Each metric is the mean of five validation scores. In each round, we trained on 8,000 students and evaluated the other 2,000. The 10,000 students in the separate competition test set have no published scores. [Fold metrics](submission/results/04_experimental_comparison/fold_metrics.csv) · [Mean metrics](submission/results/04_experimental_comparison/mean_metrics.csv)

![Mean absolute error by validation fold for the two Ridge models](submission/results/figures/slide_14.png)

## Run the analysis

Use Python 3.11 and run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_study.py
python run_sensitivity.py
```

The repository includes the [three competition files](submission/data/raw/). The loader checks `data/raw/`, `data/`, the repository root, the bundled files and the KaggleHub cache. Set `DATA_DIR` to use a specific folder containing `train.csv`, `test_x.csv` or `test.csv`, and `sample_submission.csv`. [Dataset source and checksums](submission/data/SOURCE.md)

To use Jupyter or Spyder, run `conda env create -f environment.yml` and `conda activate career-score`. Open `jupyter notebook career_score.ipynb` or `spyder --workdir . run_study.py`. In Spyder, use **F5** for the full script or **Ctrl+Enter** for the current cell. Run cells in order. The Variable Explorer shows the original and processed tables. Match rows by `student_id` to inspect an imputed value.

The root scripts write to `results/`. The [standalone submission](submission/README.md) includes the recorded outputs, a separate imputation experiment and figure generation. To reproduce all of them, run the following commands from the repository root. They replace generated files inside `submission/`.

```bash
cd submission
python run_study.py
python run_sensitivity.py
python experiments/imputation/compare.py
python run_figures.py
```

## What the models learn

The [input checks](study/data.py) validate columns, unique student IDs, disjoint splits and target bounds. We exclude IDs from the model. The [exploratory analysis](study/exploration.py) covers missing values, score distributions, correlations and student similarity. We retained every student and flagged values outside the usual interquartile range fences for review.

The baseline fills missing numbers with zero, one-hot encodes categories and represents mentor feedback with word and word-pair TF-IDF. The full pipeline also standardizes numeric inputs, flags missing and inconsistent values, and adds sentiment and role-specific skill features.

| Missing field | How the full pipeline fills it |
|---|---|
| Internship duration | Use zero months for a student with no internships. Otherwise multiply the internship count by total observed months per internship in training. Keep and flag positive durations paired with zero internships. |
| Average GitHub stars | Use zero for a student with no repositories. Otherwise estimate stars per repository from training totals. Multiply the completed average by repository count to estimate total stars. |
| Open-source contributions | Round the mean for students with 0, 1–3, 4–9 or 10+ repositories. Use the overall training mean when a group has too little information. |
| HR interview score | Fit a separate Ridge model using communication, teamwork and presentation scores. |
| LinkedIn profile score | Fit another Ridge model using CV quality, communication and certification count. Both auxiliary models fill missing inputs with training means and constrain predictions to 0–100. |
| English exam and portfolio scores | Use the training median for each field. |

Each training fold determines the imputation values, category levels, scales, vocabulary, IDF weights and term selection. We fix the shuffle seed at 42 and use Ridge with `alpha=5` and the LSQR solver. The pipeline selects the lower mean MSE of the two main experiments, retrains on all labeled students and produces [test predictions](submission/results/04_experimental_comparison/submission.csv).

## Mentor feedback and target roles

The source comments are in Turkish. The pipeline handles Turkish capitalization and negation, counts positive and critical phrases, and tracks mentions of potential separately. Sentiment equals praise minus criticism. The positive ratio divides praise by all positive and critical mentions, using zero if neither occurs. The phrase dictionary treats “however” as a sign of criticism, so context can affect its accuracy.

We keep words and adjacent word pairs that occur in at least three training comments. We rank terms by absolute Pearson correlation with training scores and retain up to 100. The [English term guide](submission/TERM_GUIDE.md) explains the selected vocabulary. The underlying text and matching rules preserve the source language so the model can reproduce the analysis.

For each of eight target roles, the pipeline subtracts the general coding score from the relevant skill score. A backend score of 82 and coding score of 70 produce a gap of 12 for an aspiring backend developer. Other roles receive zero in that column. [Feature construction](study/preprocessing.py) · [Text analysis](study/mentor.py)

## Project team

**Mustafa Can** analyzed data quality, score distributions, correlations and student similarity. **Ahmet Can Dedeağılı** developed preprocessing and mentor features, trained the Ridge models and analyzed validation errors and coefficients.

Computer Engineering, Bandırma Onyedi Eylül University · Data Mining, Fall 2026–2027

[Presentation guide](reports/presentation-guide.md) · [Methods and source guide](submission/METHODS.md) · [Original team repository](https://github.com/ahmetcandedeagili/datathon-2026-kariyer-analizi/tree/final) · [Kaggle competition](https://www.kaggle.com/competitions/datathon-2026)
