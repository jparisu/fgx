import importlib
from types import SimpleNamespace

import pandas as pd
import pytest

bikes_module = importlib.import_module("fgx.resourcing.dataseting.regression.bikes")
california_module = importlib.import_module("fgx.resourcing.dataseting.regression.california_housing")
diabetes_module = importlib.import_module("fgx.resourcing.dataseting.regression.diabetes")
wine_module = importlib.import_module("fgx.resourcing.dataseting.regression.wine_quality_red")
auto_mpg_module = importlib.import_module("fgx.resourcing.dataseting.regression.auto_mpg")
iris_module = importlib.import_module("fgx.resourcing.dataseting.classification.iris")
penguins_module = importlib.import_module("fgx.resourcing.dataseting.classification.penguins")
breast_cancer_module = importlib.import_module("fgx.resourcing.dataseting.classification.breast_cancer")


def test_bikes(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "temp": [0.1],
            "hum": [0.2],
            "windspeed": [0.3],
            "mnth": ["JAN"],
            "yr": [1],
            "cnt": [100],
        }
    )
    monkeypatch.setattr(bikes_module.pd, "read_csv", lambda _url: dataframe)

    x, y = bikes_module.bikes()
    assert list(x.columns) == ["temp", "hum", "windspeed", "mnth", "yr"]
    assert y.iloc[0] == 100

    with pytest.raises(ValueError, match="must include target"):
        bikes_module.bikes(use_columns=["temp", "hum"])


def test_california_housing(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "MedInc": [1.0],
            "HouseAge": [2.0],
            "AveRooms": [3.0],
            "AveBedrms": [4.0],
            "Population": [5.0],
            "AveOccup": [6.0],
            "Latitude": [7.0],
            "Longitude": [8.0],
            "MedHouseVal": [9.0],
        }
    )
    monkeypatch.setattr(
        california_module,
        "fetch_california_housing",
        lambda as_frame: SimpleNamespace(frame=dataframe),
    )

    x, y = california_module.california_housing()
    assert "MedHouseVal" not in x.columns
    assert y.iloc[0] == 9.0


def test_diabetes(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "age": [0.1],
            "sex": [0.2],
            "bmi": [0.3],
            "bp": [0.4],
            "s1": [0.5],
            "s2": [0.6],
            "s3": [0.7],
            "s4": [0.8],
            "s5": [0.9],
            "s6": [1.0],
            "target": [120.0],
        }
    )
    monkeypatch.setattr(diabetes_module, "load_diabetes", lambda as_frame: SimpleNamespace(frame=dataframe))

    x, y = diabetes_module.diabetes()
    assert "target" not in x.columns
    assert y.iloc[0] == 120.0


def test_wine_quality_red(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "fixed acidity": [7.4],
            "volatile acidity": [0.7],
            "citric acid": [0.0],
            "residual sugar": [1.9],
            "chlorides": [0.076],
            "free sulfur dioxide": [11.0],
            "total sulfur dioxide": [34.0],
            "density": [0.9978],
            "pH": [3.51],
            "sulphates": [0.56],
            "alcohol": [9.4],
            "quality": [5],
        }
    )
    monkeypatch.setattr(wine_module.pd, "read_csv", lambda _url, sep: dataframe)

    x, y = wine_module.wine_quality_red()
    assert "quality" not in x.columns
    assert y.iloc[0] == 5


def test_auto_mpg(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "cylinders": [8],
            "displacement": [307.0],
            "horsepower": [130.0],
            "weight": [3504.0],
            "acceleration": [12.0],
            "model year": [70],
            "mpg": [18.0],
            "car_name": ["chevrolet chevelle malibu"],
        }
    )
    monkeypatch.setattr(auto_mpg_module.pd, "read_csv", lambda _url, na_values: dataframe)

    x, y = auto_mpg_module.auto_mpg()
    assert list(x.columns) == [
        "cylinders",
        "displacement",
        "horsepower",
        "weight",
        "acceleration",
        "model_year",
    ]
    assert y.iloc[0] == 18.0


def test_iris(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "sepal length (cm)": [5.1],
            "sepal width (cm)": [3.5],
            "petal length (cm)": [1.4],
            "petal width (cm)": [0.2],
            "target": [0],
        }
    )
    monkeypatch.setattr(
        iris_module,
        "load_iris",
        lambda as_frame: SimpleNamespace(frame=dataframe, target_names=["setosa", "versicolor", "virginica"]),
    )

    x, y = iris_module.iris()
    assert "species" not in x.columns
    assert y.iloc[0] == "setosa"


def test_penguins(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "bill_length_mm": [39.1],
            "bill_depth_mm": [18.7],
            "flipper_length_mm": [181.0],
            "body_mass_g": [3750.0],
            "species": ["Adelie"],
        }
    )
    monkeypatch.setattr(penguins_module.pd, "read_csv", lambda _url: dataframe)

    x, y = penguins_module.penguins()
    assert "species" not in x.columns
    assert y.iloc[0] == "Adelie"


def test_breast_cancer(monkeypatch: pytest.MonkeyPatch) -> None:
    dataframe = pd.DataFrame(
        {
            "mean radius": [17.99],
            "mean texture": [10.38],
            "mean perimeter": [122.8],
            "mean area": [1001.0],
            "mean smoothness": [0.1184],
            "mean compactness": [0.2776],
            "mean concavity": [0.3001],
            "mean concave points": [0.1471],
            "mean symmetry": [0.2419],
            "mean fractal dimension": [0.07871],
            "target": [1],
        }
    )
    monkeypatch.setattr(breast_cancer_module, "load_breast_cancer", lambda as_frame: SimpleNamespace(frame=dataframe))

    x, y = breast_cancer_module.breast_cancer()
    assert "label" not in x.columns
    assert y.iloc[0] == "benign"
