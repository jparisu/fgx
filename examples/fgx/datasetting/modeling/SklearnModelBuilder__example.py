"""A scikit-learn model with its encoding and scaling, optionally tuned by cross-validation."""

from sklearn.ensemble import RandomForestRegressor

from fgx.datasetting import BikeSharingDatasetAsset, SklearnModelBuilder

bikes = BikeSharingDatasetAsset(features=["temp", "hum", "season"])
X, y = bikes.feature_dataframe(), bikes.target_series()

forest = SklearnModelBuilder(
    RandomForestRegressor(n_estimators=20, random_state=0), categorical_features=["season"]
)
predict = forest.fit(X, y, problem_type="regression").prediction_callable()
print(predict(X.head(3)).round(1))

searched = SklearnModelBuilder.from_preset(
    "knn", "regression", search={"n_neighbors": [5, 15]}, cv=3, rng=0
)
searched.fit(X, y, problem_type="regression")
print(searched.best_params(), round(searched.cv_score(), 3))
