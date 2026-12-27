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
from sklearn.ensemble import HistGradientBoostingClassifier
try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False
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


# How many real IDs were found
def finding_score(cands: pd.DataFrame, labels: pd.DataFrame) -> dict:
    true = labels[labels["type"].isin(["Primary", "Secondary"])]
    t = set(zip(true["article_id"], true["dataset_id"]))
    c = set(zip(cands["article_id"], cands["dataset_id"]))
    # IDs in both lists
    hit = len(t & c)
    return {"Found": len(c), "Correct": hit, "Missed": len(t) - hit,
            "Precision": round(hit / max(len(c), 1), 4), "Recall": round(hit / len(t), 4)}


# Split by article, not by row
def article_folds(labels: pd.DataFrame, seed: int = 42, n_splits: int = 5) -> list:
    articles = np.array(sorted(labels["article_id"].unique()))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [set(articles[test]) for _, test in folds.split(articles)]


# Kaggle-like test: find IDs, then classify
def end_to_end_cv(texts: dict, labels: pd.DataFrame, cands: pd.DataFrame, method: str,
                  model_type: str = "logistic", seed: int = 42) -> dict:
    lab = labels.drop_duplicates(["article_id", "dataset_id", "type"])
    lab = lab[lab["article_id"].isin(texts)].reset_index(drop=True)
    rows = build_rows(texts, zip(lab["article_id"], lab["dataset_id"]), method)
    rows["type"] = lab["type"].values
    # train on 4 parts, test on 1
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


# model inputs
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
    # numbers
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # numbers + categories + text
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
    # step 1: dataset or not
    filter_model = build_model(
        C=filter_c, class_weight="balanced", stop_words=stop_words
    ).fit(train, is_dataset)

    # step 2: Primary or Secondary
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
    # train on 4 parts, test on 1
    for held_out in article_folds(labels, seed):
        inside = data["article_id"].isin(held_out)
        models = train_two_step(data[~inside], **train_kwargs)
        preds.append(predict_two_step(models, data[inside]))
    return pd.concat(preds, ignore_index=True)


def apply_thresholds(preds: pd.DataFrame, threshold: float = 0.3,
                     primary_threshold: float = 0.5, group_blend: float = 0.0) -> pd.DataFrame:
    """Filters candidates and applies optional article+family probability smoothing."""
    # remove low probability IDs
    kept = preds[preds["probability"] >= threshold].copy()
    if kept.empty:
        return kept
    # mix with the group average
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
    # try all pairs, keep the best
    for t_f in filter_grid:
        for t_p in primary_grid:
            res = score_at(preds, labels, threshold=t_f,
                           primary_threshold=t_p, group_blend=group_blend)
            if res["F1"] > best["F1"]:
                best = {**res, "threshold": t_f, "primary_threshold": t_p}
    return best


# fewer inputs for the linear model
LINEAR_NUMERIC = [
    "mention_count", "relative_position", "n_same_family",
    "only_in_references", "in_data_availability",
]


def _article_weights(df: pd.DataFrame) -> np.ndarray:
    """Inverse-sqrt weighting so articles with 20+ candidates do not dominate the loss."""
    cnt = df.groupby("article_id")["dataset_id"].transform("size").values
    w = 1.0 / np.sqrt(cnt)
    return w / w.mean()


def _fit_family_keep_set(df: pd.DataFrame, min_articles: int) -> set:
    """Returns id_family values appearing in at least min_articles distinct articles."""
    art_cnt = df.groupby("id_family")["article_id"].nunique()
    return set(art_cnt[art_cnt >= min_articles].index)


# Replace rare ID families with OTHER
def _apply_family_prune(df: pd.DataFrame, keep_set: set) -> pd.DataFrame:
    out = df.copy()
    out["id_family_pruned"] = out["id_family"].where(
        out["id_family"].isin(keep_set), "OTHER")
    return out


def _build_pruned_linear(C: float = 0.3, class_weight="balanced",
                         stop_words="english", max_features: int = 1500) -> Pipeline:
    """Compact linear pipeline using article-pruned families and un-diluted TF-IDF."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    feats = ColumnTransformer([
        ("num", num_pipe, LINEAR_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         ["id_type", "id_family_pruned"]),
        ("txt", TfidfVectorizer(
            max_features=max_features, ngram_range=(1, 2),
            min_df=2, sublinear_tf=True, stop_words=stop_words,
        ), "context_text"),
    ])
    clf = LogisticRegression(C=C, class_weight=class_weight, max_iter=2000)
    return Pipeline([("features", feats), ("classifier", clf)])


def _fit_text_meta(train_df: pd.DataFrame, y_bin: np.ndarray,
                   stop_words=None, C: float = 0.3, seed: int = 42) -> tuple:
    """Produces leak-free inner-CV text probabilities and fits a full text model for test inference."""
    articles = np.array(sorted(train_df["article_id"].unique()))
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros(len(train_df))
    texts_arr = train_df["context_text"].fillna("").values

    for _, va_idx in kf.split(articles):
        va_mask = train_df["article_id"].isin(set(articles[va_idx])).values
        tr_mask = ~va_mask
        vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=2,
                              sublinear_tf=True, stop_words=stop_words)
        X_tr = vec.fit_transform(texts_arr[tr_mask])
        X_va = vec.transform(texts_arr[va_mask])
        clf = LogisticRegression(
            C=C, class_weight="balanced", max_iter=1000).fit(X_tr, y_bin[tr_mask])
        oof[va_mask] = clf.predict_proba(X_va)[:, 1]

    vec_full = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=2,
                               sublinear_tf=True, stop_words=stop_words)
    X_all = vec_full.fit_transform(texts_arr)
    clf_full = LogisticRegression(
        C=C, class_weight="balanced", max_iter=1000).fit(X_all, y_bin)
    return oof, vec_full, clf_full


# LightGBM, or sklearn version if not installed
def _make_tree_clf(seed: int = 42):
    if HAS_LGBM:
        return LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=15,
            min_child_samples=15, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", random_state=seed, verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=120, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=15, l2_regularization=2.0, random_state=seed,
    )


def _fit_tree_stage(train_df: pd.DataFrame, y_bin: np.ndarray,
                    stop_words=None, use_weights: bool = True, seed: int = 42) -> dict:
    """Fits a hybrid tabular + text-OOF tree model for a single stage."""
    oof_txt, vec_full, clf_full = _fit_text_meta(
        train_df, y_bin, stop_words=stop_words, C=0.3, seed=seed)
    X_df = train_df[NUMERIC + ["id_type", "id_family_pruned"]].copy()
    X_df["text_prob"] = oof_txt

    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC + ["text_prob"]),
        ("cat", OneHotEncoder(handle_unknown="ignore",
         sparse_output=False), ["id_type", "id_family_pruned"]),
    ])
    # train the tree model
    X_mat = pre.fit_transform(X_df)
    tree = _make_tree_clf(seed)
    if use_weights:
        tree.fit(X_mat, y_bin, sample_weight=_article_weights(train_df))
    else:
        tree.fit(X_mat, y_bin)
    return {"vec": vec_full, "txt_clf": clf_full, "pre": pre, "tree": tree}


# Tree model probabilities
def _predict_tree_stage(stage: dict, cands_df: pd.DataFrame) -> np.ndarray:
    txt_prob = stage["txt_clf"].predict_proba(
        stage["vec"].transform(cands_df["context_text"].fillna(""))
    )[:, 1]
    X_df = cands_df[NUMERIC + ["id_type", "id_family_pruned"]].copy()
    X_df["text_prob"] = txt_prob
    return stage["tree"].predict_proba(stage["pre"].transform(X_df))[:, 1]


def train_ensemble(train: pd.DataFrame, min_art_filter: int = 3, min_art_type: int = 5,
                   use_weights: bool = True, seed: int = 42) -> dict:
    """Trains two-step article-weighted Pruned Linear + LightGBM ensemble."""
    # Stage 1: Filter (Dataset vs Not_Dataset)
    keep_f = _fit_family_keep_set(train, min_art_filter)
    tr_f = _apply_family_prune(train, keep_f)
    y_f = (tr_f["type"] != "Not_Dataset").astype(int).values

    lin_f = _build_pruned_linear(
        C=0.3, class_weight="balanced", stop_words="english")
    fit_kw_f = {"classifier__sample_weight": _article_weights(
        tr_f)} if use_weights else {}
    lin_f.fit(tr_f, y_f, **fit_kw_f)
    tree_f = _fit_tree_stage(
        tr_f, y_f, stop_words="english", use_weights=use_weights, seed=seed)

    # Stage 2: Type (Primary vs Secondary)
    real = train[train["type"] != "Not_Dataset"]
    keep_t = _fit_family_keep_set(real, min_art_type)
    tr_t = _apply_family_prune(real, keep_t)
    y_t = (tr_t["type"] == "Primary").astype(int).values

    lin_t = _build_pruned_linear(
        C=0.3, class_weight="balanced", stop_words=None)
    fit_kw_t = {"classifier__sample_weight": _article_weights(
        tr_t)} if use_weights else {}
    lin_t.fit(tr_t, y_t, **fit_kw_t)
    tree_t = _fit_tree_stage(tr_t, y_t, stop_words=None,
                             use_weights=use_weights, seed=seed)

    return {
        "keep_f": keep_f, "lin_f": lin_f, "tree_f": tree_f,
        "keep_t": keep_t, "lin_t": lin_t, "tree_t": tree_t,
    }


def predict_ensemble(models: dict, cands: pd.DataFrame, linear_weight: float = 0.6) -> pd.DataFrame:
    """Predicts blended dataset and Primary probabilities from the Linear + Tree ensemble."""
    if cands.empty:
        return pd.DataFrame(columns=[
            "article_id", "dataset_id", "id_family", "probability", "prob_primary", "type"
        ])
    te_f = _apply_family_prune(cands, models["keep_f"])
    te_t = _apply_family_prune(cands, models["keep_t"])

    # 60% linear + 40% tree
    p_f = linear_weight * models["lin_f"].predict_proba(te_f)[:, 1] + (
        1.0 - linear_weight) * _predict_tree_stage(models["tree_f"], te_f)
    p_t = linear_weight * models["lin_t"].predict_proba(te_t)[:, 1] + (
        1.0 - linear_weight) * _predict_tree_stage(models["tree_t"], te_t)

    cols = ["article_id", "dataset_id"] + \
        (["id_family"] if "id_family" in cands.columns else [])
    out = cands[cols].copy()
    # final result
    out["probability"] = p_f
    out["prob_primary"] = p_t
    out["type"] = np.where(p_t >= 0.5, "Primary", "Secondary")
    return out


def ensemble_cv(data: pd.DataFrame, labels: pd.DataFrame, seed: int = 42,
                linear_weight: float = 0.6, **train_kwargs) -> pd.DataFrame:
    """Runs 5-fold article-grouped CV for the Linear + LightGBM ensemble."""
    preds = []
    # train on 4 parts, test on 1
    for held_out in article_folds(labels, seed):
        inside = data["article_id"].isin(held_out)
        models = train_ensemble(data[~inside], seed=seed, **train_kwargs)
        preds.append(predict_ensemble(
            models, data[inside], linear_weight=linear_weight))
    return pd.concat(preds, ignore_index=True)
