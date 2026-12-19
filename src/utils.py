from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")


def compute_competition_f1(pred_df: pd.DataFrame, true_df: pd.DataFrame) -> dict:
    """
    Computes Precision, Recall, and Micro F1-Score on unique (article_id, dataset_id, type)
    tuples, filtering out 'Missing' predictions as required by the competition.
    """
    true_valid = true_df[true_df["type"].isin(["Primary", "Secondary"])]
    pred_valid = pred_df[pred_df["type"].isin(["Primary", "Secondary"])]

    true_set = set(zip(true_valid["article_id"],
                   true_valid["dataset_id"], true_valid["type"]))
    pred_set = set(zip(pred_valid["article_id"],
                   pred_valid["dataset_id"], pred_valid["type"]))

    tp = len(true_set.intersection(pred_set))
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision +
                                     recall) if (precision + recall) > 0 else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
    }


def save_submission(X_df: pd.DataFrame, predictions, output_path: str = "submissions/submission.csv") -> pd.DataFrame:
    """
    Formats predictions into the required Kaggle submission structure:
    row_id, article_id, dataset_id, type (excluding 'Missing' rows and duplicates).
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({
        "article_id": X_df["article_id"].values,
        "dataset_id": X_df["dataset_id"].values,
        "type": predictions,
    })
    sub = sub[sub["type"].isin(["Primary", "Secondary"])
              ].drop_duplicates().reset_index(drop=True)
    sub.index.name = "row_id"
    sub.reset_index(inplace=True)
    sub.to_csv(output_path, index=False)
    return sub
