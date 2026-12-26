import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from src.data import build_rows, preprocess
from src.utils import compute_competition_f1


def train_baseline(preprocessor, X_train: pd.DataFrame, y_train: pd.Series, model_type: str = "logistic", random_state: int = 42):
    """
    Builds and fits a baseline Pipeline combining the preprocessor and a simple classifier.
    Supported model_type values: 'dummy', 'decision_tree', 'logistic'.
    """
    if model_type == "dummy":
        clf = DummyClassifier(strategy="stratified", random_state=random_state)
    elif model_type == "decision_tree":
        clf = DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=random_state)
    elif model_type == "logistic":
        clf = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=500, random_state=random_state)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])

    model_pipeline.fit(X_train, y_train)
    return model_pipeline


def evaluate_model(model_pipeline, X_eval: pd.DataFrame, y_eval: pd.Series) -> dict:
    """
    Predicts classes on X_eval and evaluates using the official Make Data Count Micro F1 metric.
    """
    preds = model_pipeline.predict(X_eval)

    pred_df = pd.DataFrame({
        "article_id": X_eval["article_id"].values,
        "dataset_id": X_eval["dataset_id"].values,
        "type": preds,
    })

    true_df = pd.DataFrame({
        "article_id": X_eval["article_id"].values,
        "dataset_id": X_eval["dataset_id"].values,
        "type": y_eval.values,
    })

    return compute_competition_f1(pred_df, true_df)


def finding_score(cands: pd.DataFrame, labels: pd.DataFrame) -> dict:
    true = labels[labels["type"].isin(["Primary", "Secondary"])]
    t = set(zip(true["article_id"], true["dataset_id"]))
    c = set(zip(cands["article_id"], cands["dataset_id"]))
    hit = len(t & c)
    return {"Found": len(c), "Correct": hit, "Missed": len(t) - hit,
            "Precision": round(hit / max(len(c), 1), 4), "Recall": round(hit / len(t), 4)}


def article_folds(labels: pd.DataFrame, seed: int = 42, n_splits: int = 5) -> list:
    articles = np.array(sorted(labels["article_id"].unique()))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [set(articles[test]) for _, test in folds.split(articles)]


def end_to_end_cv(texts: dict, labels: pd.DataFrame, cands: pd.DataFrame, method: str,
                  model_type: str = "logistic", seed: int = 42) -> dict:
    lab = labels.drop_duplicates(["article_id", "dataset_id", "type"])
    lab = lab[lab["article_id"].isin(texts)].reset_index(drop=True)
    rows = build_rows(texts, zip(lab["article_id"], lab["dataset_id"]), method)
    rows["type"] = lab["type"].values
    preds = []
    for held_out in article_folds(labels, seed):
        train = rows[~rows["article_id"].isin(held_out)]
        test = cands[cands["article_id"].isin(held_out)]
        prep, _ = preprocess(train)
        model = train_baseline(prep, train.drop(
            columns="type"), train["type"], model_type)
        preds.append(test[["article_id", "dataset_id"]
                          ].assign(type=model.predict(test)))
    return compute_competition_f1(pd.concat(preds), labels)


NUMERIC = ["mention_count", "relative_position", "n_same_family"]
CATEGORICAL = ["id_type", "id_family"]


def build_model() -> Pipeline:
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    features = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), CATEGORICAL),
        ("txt", TfidfVectorizer(max_features=1500, ngram_range=(1, 2), sublinear_tf=True,
                                stop_words="english"), "context_text"),
    ])
    classifier = LogisticRegression(
        C=0.3, class_weight="balanced", max_iter=2000)
    return Pipeline([("features", features), ("classifier", classifier)])


def train_two_step(train: pd.DataFrame) -> tuple:
    is_dataset = train["type"] != "Not_Dataset"
    filter_model = build_model().fit(train, is_dataset)
    real = train[is_dataset]
    type_model = build_model().fit(real, real["type"])
    return filter_model, type_model


def predict_two_step(models: tuple, cands: pd.DataFrame) -> pd.DataFrame:
    if cands.empty:
        return pd.DataFrame(columns=["article_id", "dataset_id", "probability", "type"])
    filter_model, type_model = models
    out = cands[["article_id", "dataset_id"]].copy()
    out["probability"] = filter_model.predict_proba(cands)[:, 1]
    out["type"] = type_model.predict(cands)
    return out


def two_step_cv(data: pd.DataFrame, labels: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    preds = []
    for held_out in article_folds(labels, seed):
        inside = data["article_id"].isin(held_out)
        preds.append(predict_two_step(
            train_two_step(data[~inside]), data[inside]))
    return pd.concat(preds, ignore_index=True)


def score_at(preds: pd.DataFrame, labels: pd.DataFrame, threshold: float = 0.3) -> dict:
    return compute_competition_f1(preds[preds["probability"] >= threshold], labels)
