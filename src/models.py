import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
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
