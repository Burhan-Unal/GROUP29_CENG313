import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.candidates import article_folds
from src.utils import compute_competition_f1

NUMERIC = ["mention_count", "relative_position", "n_same_family"]
CATEGORICAL = ["id_type", "id_family"]


def id_family(dataset_id: str) -> str:
    doi = re.match(r"https://doi\.org/(10\.\d+)", dataset_id)
    if doi:
        return doi.group(1)
    letters = re.match(r"[A-Za-z_-]*", dataset_id).group(0).strip("_-")
    return letters or "digits"


def add_features(cands: pd.DataFrame) -> pd.DataFrame:
    df = cands.copy()
    df["id_family"] = df["dataset_id"].map(id_family)
    counts = df.groupby(["article_id", "id_family"])["dataset_id"].transform("size")
    df["n_same_family"] = np.log1p(counts)
    return df


def add_targets(cands: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    valid = labels[labels["type"].isin(["Primary", "Secondary"])]
    answers = {(a, d): t for a, d, t in zip(valid["article_id"], valid["dataset_id"], valid["type"])}
    df = cands.copy()
    df["type"] = [answers.get(pair, "Not_Dataset") for pair in zip(df["article_id"], df["dataset_id"])]
    return df


def build_model() -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    features = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), CATEGORICAL),
        ("txt", TfidfVectorizer(max_features=1500, ngram_range=(1, 2), sublinear_tf=True,
                                stop_words="english"), "context_text"),
    ])
    classifier = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000)
    return Pipeline([("features", features), ("classifier", classifier)])


def train_two_step(train: pd.DataFrame) -> tuple:
    is_dataset = train["type"] != "Not_Dataset"
    filter_model = build_model().fit(train, is_dataset)
    real = train[is_dataset]
    type_model = build_model().fit(real, real["type"])
    return filter_model, type_model


def predict_two_step(models: tuple, cands: pd.DataFrame) -> pd.DataFrame:
    filter_model, type_model = models
    out = cands[["article_id", "dataset_id"]].copy()
    out["probability"] = filter_model.predict_proba(cands)[:, 1]
    out["type"] = type_model.predict(cands)
    return out


def two_step_cv(data: pd.DataFrame, labels: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    preds = []
    for held_out in article_folds(labels, seed):
        inside = data["article_id"].isin(held_out)
        preds.append(predict_two_step(train_two_step(data[~inside]), data[inside]))
    return pd.concat(preds, ignore_index=True)


def score_at(preds: pd.DataFrame, labels: pd.DataFrame, threshold: float = 0.3) -> dict:
    return compute_competition_f1(preds[preds["probability"] >= threshold], labels)
