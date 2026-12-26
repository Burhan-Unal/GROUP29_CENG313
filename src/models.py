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


NUMERIC = [
    "mention_count", "relative_position", "last_relative_position", "mention_span",
    "context_char_len", "n_same_family", "n_total_cands", "family_share",
    "only_in_references", "in_data_availability", "in_methods",
    "primary_cue_count", "secondary_cue_count", "cue_diff", "has_data_word",
]
CATEGORICAL = ["id_type", "id_family"]


def build_model(C: float = 0.5, class_weight="balanced", stop_words=None,
                max_features: int = 3000, ngram_range: tuple = (1, 3)) -> Pipeline:
    """Builds a hybrid tabular + TF-IDF Logistic Regression pipeline."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    features = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), CATEGORICAL),
        ("txt", TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            sublinear_tf=True,
            stop_words=stop_words,
        ), "context_text"),
    ])
    classifier = LogisticRegression(
        C=C, class_weight=class_weight, max_iter=2000)
    return Pipeline([("features", features), ("classifier", classifier)])


def train_two_step(train: pd.DataFrame, filter_c: float = 0.5, type_c: float = 0.5,
                   type_class_weight=None, stop_words=None) -> tuple:
    """Trains stage-1 dataset filter and stage-2 Primary/Secondary classifier."""
    is_dataset = train["type"] != "Not_Dataset"
    filter_model = build_model(
        C=filter_c, class_weight="balanced", stop_words=stop_words
    ).fit(train, is_dataset)

    real = train[is_dataset]
    type_model = build_model(
        C=type_c, class_weight=type_class_weight, stop_words=stop_words
    ).fit(real, real["type"])
    return filter_model, type_model


def predict_two_step(models: tuple, cands: pd.DataFrame) -> pd.DataFrame:
    """Predicts dataset probability and Primary probability for each candidate."""
    if cands.empty:
        return pd.DataFrame(columns=[
            "article_id", "dataset_id", "id_family", "probability", "prob_primary", "type"
        ])
    filter_model, type_model = models
    cols = ["article_id", "dataset_id"] + \
        (["id_family"] if "id_family" in cands.columns else [])
    out = cands[cols].copy()

    out["probability"] = filter_model.predict_proba(cands)[:, 1]
    primary_idx = list(type_model.classes_).index("Primary")
    out["prob_primary"] = type_model.predict_proba(cands)[:, primary_idx]
    out["type"] = np.where(out["prob_primary"] >= 0.5, "Primary", "Secondary")
    return out


def two_step_cv(data: pd.DataFrame, labels: pd.DataFrame, seed: int = 42, **train_kwargs) -> pd.DataFrame:
    """Runs 5-fold article-grouped cross-validation for the two-step pipeline."""
    preds = []
    for held_out in article_folds(labels, seed):
        inside = data["article_id"].isin(held_out)
        models = train_two_step(data[~inside], **train_kwargs)
        preds.append(predict_two_step(models, data[inside]))
    return pd.concat(preds, ignore_index=True)


def apply_thresholds(preds: pd.DataFrame, threshold: float = 0.3,
                     primary_threshold: float = 0.5, group_blend: float = 0.0) -> pd.DataFrame:
    """Filters candidates and applies optional article+family probability smoothing."""
    kept = preds[preds["probability"] >= threshold].copy()
    if kept.empty:
        return kept
    if group_blend > 0.0 and "id_family" in kept.columns:
        group_mean = kept.groupby(["article_id", "id_family"])[
            "prob_primary"].transform("mean")
        p_final = (1.0 - group_blend) * \
            kept["prob_primary"] + group_blend * group_mean
    else:
        p_final = kept["prob_primary"]
    kept["type"] = np.where(
        p_final >= primary_threshold, "Primary", "Secondary")
    return kept


def score_at(preds: pd.DataFrame, labels: pd.DataFrame, threshold: float = 0.3,
             primary_threshold: float = 0.5, group_blend: float = 0.0) -> dict:
    """Computes official competition Micro F1 at given stage-1 and stage-2 thresholds."""
    kept = apply_thresholds(preds, threshold, primary_threshold, group_blend)
    return compute_competition_f1(kept, labels)


def tune_thresholds(preds: pd.DataFrame, labels: pd.DataFrame,
                    filter_grid=None, primary_grid=None, group_blend: float = 0.0) -> dict:
    """Grid-searches stage-1 filter and stage-2 Primary thresholds on OOF predictions."""
    filter_grid = filter_grid or [round(x, 2)
                                  for x in np.arange(0.20, 0.65, 0.05)]
    primary_grid = primary_grid or [
        round(x, 2) for x in np.arange(0.35, 0.70, 0.05)]
    best = {"F1": -1.0, "threshold": 0.3, "primary_threshold": 0.5}
    for t_f in filter_grid:
        for t_p in primary_grid:
            res = score_at(preds, labels, threshold=t_f,
                           primary_threshold=t_p, group_blend=group_blend)
            if res["F1"] > best["F1"]:
                best = {**res, "threshold": t_f, "primary_threshold": t_p}
    return best
