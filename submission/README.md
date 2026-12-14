# Predicting career scores from student profiles

Bandırma Onyedi Eylül University, Computer Engineering, Data Mining, Fall 2026–2027

Mustafa Can (2211504074) and Ahmet Can Dedeağılı (2211504005). Slide 21 describes each member’s contributions.

## Run the project

Extract the entire package. Open a terminal here with Python 3.11. The three original files are included. Leave DATA_DIR unset to use them. The scripts run locally and replace generated results. Close interactive plot windows to continue or set MPLBACKEND to Agg.

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_study.py
python run_sensitivity.py
python experiments/imputation/compare.py
python run_figures.py
```

For Spyder or Jupyter, run `conda env create -f environment.yml` and `conda activate career-score`. The [notebook](career_score.ipynb) follows the same workflow. See [methods and results](METHODS.md) for the model, metrics and source guide.

## Submission contents

| Required material | Location |
|---|---|
| Presentation and team contributions | [English PowerPoint](presentation/Career_Scores_EN.pptx) |
| Original files and source | [Raw CSVs](data/raw/), [source links and checksums](data/SOURCE.md) |
| Processed datasets | [Training](results/03_preprocessing/training.csv) and [test](results/03_preprocessing/test.csv) |
| Application code | [Study modules](study/), [tests](tests/), [additional experiment](experiments/imputation/) and the scripts above |
| Dependencies | [Python packages](requirements.txt) and [Conda environment](environment.yml) |
| Statistics and similarity | [Training statistics](results/01_data_understanding/training_statistics.csv), [distances](results/02_similarity/) and [correlations](results/06_mentor_analysis/) and [English term guide](TERM_GUIDE.md) |
| Figures | [English PNGs](results/figures/) |
| Model fitting and validation | [Fold results](results/04_experimental_comparison/fold_metrics.csv), [mean results](results/04_experimental_comparison/mean_metrics.csv) and [test predictions](results/04_experimental_comparison/submission.csv) |
| Comparisons | [Fold chart](results/figures/slide_14.png), [feature groups](results/05_additional_experiments/), [text variants](results/06_mentor_analysis/ablation_summary.csv) and [imputation](experiments/imputation/imputation_folds.csv) |

The reference five-fold MSE is 87.642 with minimal preprocessing and 86.202 with full preprocessing. Test scores are unavailable. Runtime and small numerical differences can depend on the linear algebra backend and thread settings. The presentation reports original timings, while the included CSVs record the English rerun.
