"""Compare median and field-specific imputation under identical validation splits."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[1]))
from study.data import load_data, TARGET
from study.experiments import estimator, predictors, validation_splits, regression_scores
from study.preprocessing import TOTAL, REPOS, STARS

class MedianWithTotal(SimpleImputer):
    def transform(self, X):
        filled = super().transform(X)
        # Recompute the product after filling its factors to maintain consistent units.
        filled[:, X.columns.get_loc(TOTAL)] = (
            filled[:, X.columns.get_loc(REPOS)] * filled[:, X.columns.get_loc(STARS)]
        )
        return filled

# Change only the numeric imputer and verify the original fold metrics.
def compare():
    _, train, _, _ = load_data()
    x = predictors(train, True)
    y = train[TARGET]
    rows = []
    for fold, (fit, valid) in enumerate(validation_splits(train), 1):
        for label in ['Median', 'Field rules']:
            model = estimator(x, True)
            if label == 'Median':
                model.set_params(columntransformer__numeric__profileimputer=MedianWithTotal(
                    strategy='median', add_indicator=True, keep_empty_features=True))
            model.fit(x.iloc[fit], y.iloc[fit])
            prediction = model.predict(x.iloc[valid]).clip(0, 100)
            rows.append(dict(fold=fold, method=label, **regression_scores(y.iloc[valid], prediction)))
    results = pd.DataFrame(rows)
    saved = pd.read_csv(out.parents[1]/'results/04_experimental_comparison/fold_metrics.csv')
    for metric in ['MSE','RMSE','MAE','R2']:
        np.testing.assert_allclose(results.loc[results.method=='Field rules',metric],
                                   saved.loc[saved.experiment.str.startswith('II'),metric],atol=1e-5)
    results.to_csv(out/'imputation_folds.csv',index=False)
    print(results.groupby('method').mean().to_string())
if __name__ == '__main__':
    compare()
