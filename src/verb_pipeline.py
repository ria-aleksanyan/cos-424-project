"""Tune and score the Ego4D verb labelers, then apply them once to AgiBot.

Settings are chosen on the Ego4D training rows only. The AgiBot leftovers
are built the same way as the home leftovers and are not used to tune.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.eg04d_join import (
    build_joined_table,
    head_verb,
    shared_verb_rows,
    strip_verb,
    tokenize,
    verb_surfaces,
    without_shared_videos,
)

ROOT = Path(__file__).resolve().parents[1]
EGO4D_DIR = Path("/Users/riaaleksanyan/data/ego4d")
if not EGO4D_DIR.exists():
    EGO4D_DIR = ROOT / "data" / "ego4d"
AGIBOT_TASK_DIR = Path("/Users/riaaleksanyan/data/agibot/task_info")
AGREED_PATH = ROOT / "agibot-labels" / "agibot-37-command-verb.csv"
FULL_PATH = ROOT / "agibot-labels" / "agibot-37-process.csv"

LR_C = (0.01, 0.1, 1.0, 10.0)
LR_WEIGHTS = (None, "balanced")
MLP_LAYERS = ((64,), (64, 64))
MLP_ALPHA = (0.01, 0.1)
PAIRS = (("move", "hold"), ("hold", "move"), ("move", "lift"), ("lift", "move"))


def shared_verbs(ego_dir: Path, task_dir: Path) -> list[str]:
    matches = sorted(Path(ego_dir).rglob("fho_lta_taxonomy.json"))
    payload = json.loads(matches[0].read_text(encoding="utf-8"))
    heads = {head_verb(label) for label in payload["verbs"]}
    heads.discard("")
    skills: set[str] = set()
    for path in sorted(Path(task_dir).glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            continue
        for episode in rows:
            if not isinstance(episode, dict):
                continue
            info = episode.get("label_info") or episode.get("lable_info") or {}
            for action in info.get("action_config") or []:
                if isinstance(action, dict) and action.get("skill"):
                    skills.add(str(action["skill"]).strip().lower())
    return sorted(heads & skills)


def ego4d_splits(data_dir: Path, task_dir: Path):
    cache = ROOT / "data" / "ego4d_shared_rows.pkl"
    if cache.exists():
        stored = pd.read_pickle(cache)
        return stored["train"], stored["val"], stored["shared"], stored["report"]
    notes, _counts = build_joined_table(data_dir)
    cleaned, _kept_counts, report = without_shared_videos(notes, data_dir)
    shared = shared_verbs(data_dir, task_dir)
    frame = _shared_rows(cleaned, shared)
    train = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    val = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"train": train, "val": val, "shared": shared, "report": report}, cache)
    return train, val, shared, report


def _shared_rows(notes: pd.DataFrame, shared: list[str]) -> pd.DataFrame:
    shared_set = {str(verb) for verb in shared}
    kept = notes.loc[~notes["ambiguous"]].copy()
    heads = kept["verb"].map(head_verb)
    kept = kept.loc[heads.isin(shared_set)].copy()
    kept["verb"] = heads.loc[heads.isin(shared_set)].to_numpy()
    return kept.reset_index(drop=True)


def agibot_tables(agreed_path: Path, full_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    agreed = pd.read_csv(agreed_path)
    agreed["verb"] = agreed["verb"].astype(str).str.lower()
    agreed["leftover"] = [
        " ".join(strip_verb(command, verb))
        for command, verb in zip(agreed["command"], agreed["verb"], strict=True)
    ]
    full = pd.read_csv(full_path)
    both = full["ria_chosen"].astype(str).str.len().gt(0) & full["naomi_chosen"].astype(str).str.len().gt(0)
    agreed_mask = full["agreed_label"].astype(str).str.lower().ne("no agreement")
    summary = pd.Series(
        {
            "agreed_rows": int(len(agreed)),
            "full_rows": int(len(full)),
            "disagreements": int((~agreed_mask).sum()),
            "rows_labeled_by_both": int(both.sum()),
        },
        name="value",
    )
    return agreed, summary


def build_rule(shared: list[str], train_verbs: pd.Series):
    floor = str(train_verbs.value_counts().idxmax())
    surfaces: dict[str, set[str]] = {}
    for verb in shared:
        for form in verb_surfaces(verb):
            surfaces.setdefault(form, set()).add(verb)

    def predict(text: object) -> str:
        matched: set[str] = set()
        for word in tokenize(text):
            matched |= surfaces.get(word, set())
        if len(matched) == 1:
            return next(iter(matched))
        return floor

    return predict, floor


def metrics(y_true, y_pred) -> tuple[float, float]:
    y_true = pd.Series(y_true).astype(str)
    y_pred = pd.Series(y_pred).astype(str)
    present = sorted(set(y_true))
    return (
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)),
    )


def _folds(y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y)
    counts = pd.Series(y).value_counts()
    rare = set(counts[counts < 5].index.astype(str))
    if not rare:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        return list(splitter.split(np.zeros(len(y)), y))
    common = np.flatnonzero(~pd.Series(y).isin(rare).to_numpy())
    rare_idx = np.flatnonzero(pd.Series(y).isin(rare).to_numpy())
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    folds = []
    for train_i, test_i in splitter.split(common, y[common]):
        folds.append((np.concatenate([common[train_i], rare_idx]), common[test_i]))
    return folds


def _cv_macro_f1(fit_predict, x, y, folds) -> float:
    scores = []
    for train_i, test_i in folds:
        pred = fit_predict(x, y, train_i, test_i)
        _acc, macro = metrics(y[test_i], pred)
        scores.append(macro)
    return float(np.mean(scores))


def tune_word_logistic(texts: pd.Series, y: np.ndarray, folds) -> dict:
    texts = texts.fillna("").astype(str)
    best = None
    rows = []
    for c in LR_C:
        for weight in LR_WEIGHTS:
            def fit_predict(x, labels, train_i, test_i, c=c, weight=weight):
                pipe = Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                        (
                            "clf",
                            LogisticRegression(
                                C=c,
                                class_weight=weight,
                                max_iter=400,
                                random_state=0,
                            ),
                        ),
                    ]
                )
                pipe.fit(x.iloc[train_i], labels[train_i])
                return pipe.predict(x.iloc[test_i])

            score = _cv_macro_f1(fit_predict, texts, y, folds)
            row = {"C": c, "class_weight": weight if weight else "none", "macro_f1": score}
            rows.append(row)
            if best is None or score > best["macro_f1"]:
                best = row
    return {"best": best, "grid": pd.DataFrame(rows)}


def tune_embedding_logistic(x: np.ndarray, y: np.ndarray, folds) -> dict:
    best = None
    rows = []
    for c in LR_C:
        for weight in LR_WEIGHTS:
            def fit_predict(features, labels, train_i, test_i, c=c, weight=weight):
                clf = LogisticRegression(
                    C=c,
                    class_weight=weight,
                    max_iter=400,
                    random_state=0,
                )
                clf.fit(features[train_i], labels[train_i])
                return clf.predict(features[test_i])

            score = _cv_macro_f1(fit_predict, x, y, folds)
            row = {"C": c, "class_weight": weight if weight else "none", "macro_f1": score}
            rows.append(row)
            if best is None or score > best["macro_f1"]:
                best = row
    return {"best": best, "grid": pd.DataFrame(rows)}


def tune_mlp(x, y: np.ndarray, folds, sparse_text: bool) -> dict:
    best = None
    rows = []
    for layers in MLP_LAYERS:
        for alpha in MLP_ALPHA:
            def fit_predict(features, labels, train_i, test_i, layers=layers, alpha=alpha):
                clf = MLPClassifier(
                    hidden_layer_sizes=layers,
                    alpha=alpha,
                    max_iter=400,
                    early_stopping=True,
                    random_state=0,
                )
                if sparse_text:
                    pipe = Pipeline(
                        [
                            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                            ("clf", clf),
                        ]
                    )
                    pipe.fit(features.iloc[train_i], labels[train_i])
                    return pipe.predict(features.iloc[test_i])
                clf.fit(features[train_i], labels[train_i])
                return clf.predict(features[test_i])

            score = _cv_macro_f1(fit_predict, x, y, folds)
            row = {"layers": layers, "alpha": alpha, "macro_f1": score}
            rows.append(row)
            if best is None or score > best["macro_f1"]:
                best = row
    return {"best": best, "grid": pd.DataFrame(rows)}


def fit_word(texts, y, c, weight):
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    class_weight=weight,
                    max_iter=400,
                    random_state=0,
                ),
            ),
        ]
    )
    pipe.fit(texts.fillna("").astype(str), y)
    return pipe


def fit_embedding_logistic(x, y, c, weight):
    clf = LogisticRegression(C=c, class_weight=weight, max_iter=400, random_state=0)
    clf.fit(x, y)
    return clf


def fit_mlp(x, y, layers, alpha, sparse_text: bool):
    clf = MLPClassifier(
        hidden_layer_sizes=layers,
        alpha=alpha,
        max_iter=400,
        early_stopping=True,
        random_state=0,
    )
    if sparse_text:
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
                ("clf", clf),
            ]
        )
        pipe.fit(x.fillna("").astype(str), y)
        return pipe
    clf.fit(x, y)
    return clf


def weight_value(name: str):
    return None if name in (None, "none") else name


def pair_counts(y_true, y_pred, leftovers) -> pd.DataFrame:
    y_true = pd.Series(y_true).astype(str).reset_index(drop=True)
    y_pred = pd.Series(y_pred).astype(str).reset_index(drop=True)
    leftovers = pd.Series(leftovers).fillna("").astype(str).reset_index(drop=True)
    rows = []
    for true, pred in PAIRS:
        mask = (y_true == true) & (y_pred == pred)
        words = []
        for text in leftovers.loc[mask]:
            words.extend(tokenize(text))
        top = pd.Series(words, dtype="object").value_counts().head(5)
        rows.append(
            {
                "true": true,
                "predicted": pred,
                "n": int(mask.sum()),
                "top_leftover_words": ", ".join(f"{word} {count}" for word, count in top.items()),
            }
        )
    return pd.DataFrame(rows)


def fit_untuned_labelers(notes: pd.DataFrame, shared: list[str] | set[str]) -> dict:
    """Fit the untuned rule, word-count, and embedding labelers.

    The returned dict keeps the fitted models, the frozen encoder, the train
    and validation frames, and the metrics function used to score later predictions.
    """
    from sentence_transformers import SentenceTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    shared_list = [str(verb) for verb in shared]
    frame = shared_verb_rows(notes, shared_list)
    train = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    val = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    if train.empty or val.empty:
        raise ValueError("The shared-verb split has no training or no validation rows.")
    rule_one, floor = build_rule(shared_list, train["verb"])

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    x_train = vectorizer.fit_transform(train["leftover"].fillna(""))
    x_val = vectorizer.transform(val["leftover"].fillna(""))
    word_model = LogisticRegression(max_iter=400, random_state=0)
    word_model.fit(x_train, train["verb"])
    word_pred = word_model.predict(x_val)

    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
    )
    emb_train = encode(encoder, train["leftover"])
    emb_val = encode(encoder, val["leftover"])
    embedding_model = LogisticRegression(max_iter=400, random_state=0)
    embedding_model.fit(emb_train, train["verb"])
    embedding_pred = embedding_model.predict(emb_val)
    rule_pred = val["leftover"].map(rule_one).to_numpy()

    masks = {
        "all validation rows": pd.Series(True, index=val.index),
        "participant overlap removed": ~val["participant_in_train"].astype(bool),
    }
    predictions = {
        "word count": word_pred,
        "sentence embedding": embedding_pred,
        "rule": rule_pred,
    }
    rows: list[dict] = []
    for program, pred in predictions.items():
        for subset, mask in masks.items():
            accuracy, macro_f1 = metrics(val.loc[mask, "verb"], pred[mask.to_numpy()])
            rows.append(
                {
                    "program": program,
                    "rows": subset,
                    "n": int(mask.sum()),
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                }
            )
    summary = pd.Series(
        {
            "shared_verbs": int(len(shared_list)),
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "floor_verb": floor,
            "verbs_in_validation": int(val["verb"].nunique()),
        },
        name="value",
    )
    return {
        "train": train,
        "val": val,
        "floor": floor,
        "rule_one": rule_one,
        "rule_pred": rule_pred,
        "vectorizer": vectorizer,
        "word_model": word_model,
        "word_pred": word_pred,
        "encoder": encoder,
        "emb_train": emb_train,
        "emb_val": emb_val,
        "embedding_model": embedding_model,
        "embedding_pred": embedding_pred,
        "metrics": metrics,
        "summary": summary,
        "scores": pd.DataFrame(rows),
    }


def encode(model, texts: pd.Series) -> np.ndarray:
    return model.encode(
        texts.fillna("").astype(str).tolist(),
        batch_size=128,
        show_progress_bar=False,
        convert_to_numpy=True,
    )


def run() -> dict[str, pd.DataFrame]:
    from sentence_transformers import SentenceTransformer

    train, val, shared, report = ego4d_splits(EGO4D_DIR, AGIBOT_TASK_DIR)
    print(f"ego4d ready train={len(train)} val={len(val)}", flush=True)
    agreed, label_summary = agibot_tables(AGREED_PATH, FULL_PATH)
    print(f"agibot agreed={len(agreed)}", flush=True)
    y_train = train["verb"].astype(str).to_numpy()
    folds = _folds(y_train)
    rare = train["verb"].value_counts()
    rare = rare[rare < 5]

    word_tune = tune_word_logistic(train["leftover"], y_train, folds)
    print("word logistic tuned", word_tune["best"], flush=True)
    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        local_files_only=True,
    )
    emb_train = encode(encoder, train["leftover"])
    emb_val = encode(encoder, val["leftover"])
    emb_agibot = encode(encoder, agreed["leftover"])
    emb_tune = tune_embedding_logistic(emb_train, y_train, folds)
    print("embedding logistic tuned", emb_tune["best"], flush=True)
    word_mlp = tune_mlp(train["leftover"], y_train, folds, sparse_text=True)
    print("word perceptron tuned", word_mlp["best"], flush=True)
    emb_mlp = tune_mlp(emb_train, y_train, folds, sparse_text=False)
    print("embedding perceptron tuned", emb_mlp["best"], flush=True)

    word_best = word_tune["best"]
    emb_best = emb_tune["best"]
    word_mlp_best = word_mlp["best"]
    emb_mlp_best = emb_mlp["best"]
    word_model = fit_word(
        train["leftover"], y_train, word_best["C"], weight_value(word_best["class_weight"])
    )
    word_untuned = fit_word(train["leftover"], y_train, 1.0, None)
    emb_model = fit_embedding_logistic(
        emb_train, y_train, emb_best["C"], weight_value(emb_best["class_weight"])
    )
    emb_untuned = fit_embedding_logistic(emb_train, y_train, 1.0, None)
    word_net = fit_mlp(
        train["leftover"],
        y_train,
        word_mlp_best["layers"],
        word_mlp_best["alpha"],
        sparse_text=True,
    )
    emb_net = fit_mlp(
        emb_train,
        y_train,
        emb_mlp_best["layers"],
        emb_mlp_best["alpha"],
        sparse_text=False,
    )
    rule_one, floor = build_rule(shared, train["verb"])

    predictions = {
        "rule": val["leftover"].map(rule_one).to_numpy(),
        "word count untuned": word_untuned.predict(val["leftover"].fillna("").astype(str)),
        "word count tuned": word_model.predict(val["leftover"].fillna("").astype(str)),
        "sentence embedding untuned": emb_untuned.predict(emb_val),
        "sentence embedding tuned": emb_model.predict(emb_val),
        "word perceptron": word_net.predict(val["leftover"].fillna("").astype(str)),
        "embedding perceptron": emb_net.predict(emb_val),
    }
    agibot_predictions = {
        "rule": agreed["leftover"].map(rule_one).to_numpy(),
        "word count untuned": word_untuned.predict(agreed["leftover"].fillna("").astype(str)),
        "word count tuned": word_model.predict(agreed["leftover"].fillna("").astype(str)),
        "sentence embedding untuned": emb_untuned.predict(emb_agibot),
        "sentence embedding tuned": emb_model.predict(emb_agibot),
        "word perceptron": word_net.predict(agreed["leftover"].fillna("").astype(str)),
        "embedding perceptron": emb_net.predict(emb_agibot),
    }
    overlap = ~val["participant_in_train"].astype(bool).to_numpy()
    score_rows = []
    for name, pred in predictions.items():
        for subset, mask in (
            ("all validation rows", np.ones(len(val), dtype=bool)),
            ("participant overlap removed", overlap),
        ):
            accuracy, macro = metrics(val.loc[mask, "verb"], pred[mask])
            score_rows.append(
                {"dataset": "Ego4D validation", "program": name, "rows": subset, "n": int(mask.sum()), "accuracy": accuracy, "macro_f1": macro}
            )
    both_verbs = sorted(set(val["verb"].astype(str)) & set(agreed["verb"].astype(str)))
    for name, pred in agibot_predictions.items():
        accuracy, macro = metrics(agreed["verb"], pred)
        home = predictions[name]
        home_mask = val["verb"].astype(str).isin(both_verbs).to_numpy()
        robot_mask = agreed["verb"].astype(str).isin(both_verbs).to_numpy()
        _home_acc, home_f1 = metrics(val.loc[home_mask, "verb"], home[home_mask])
        _robot_acc, robot_f1 = metrics(agreed.loc[robot_mask, "verb"], pred[robot_mask])
        score_rows.append(
            {
                "dataset": "AgiBot agreed",
                "program": name,
                "rows": "agreed commands",
                "n": int(len(agreed)),
                "accuracy": accuracy,
                "macro_f1": macro,
                "shared_verb_macro_f1": robot_f1,
                "ego4d_same_verbs_macro_f1": home_f1,
                "drop": home_f1 - robot_f1,
            }
        )
    scores = pd.DataFrame(score_rows)
    pairs = []
    for name, pred in predictions.items():
        table = pair_counts(val["verb"], pred, val["leftover"])
        table.insert(0, "program", name)
        table.insert(0, "dataset", "Ego4D validation")
        pairs.append(table)
    for name, pred in agibot_predictions.items():
        table = pair_counts(agreed["verb"], pred, agreed["leftover"])
        table.insert(0, "program", name)
        table.insert(0, "dataset", "AgiBot agreed")
        pairs.append(table)
    chosen = pd.DataFrame(
        [
            {"program": "word count tuned", **{k: word_best[k] for k in ("C", "class_weight", "macro_f1")}},
            {"program": "sentence embedding tuned", **{k: emb_best[k] for k in ("C", "class_weight", "macro_f1")}},
            {"program": "word perceptron", "layers": word_mlp_best["layers"], "alpha": word_mlp_best["alpha"], "macro_f1": word_mlp_best["macro_f1"]},
            {"program": "embedding perceptron", "layers": emb_mlp_best["layers"], "alpha": emb_mlp_best["alpha"], "macro_f1": emb_mlp_best["macro_f1"]},
        ]
    )
    return {
        "leakage": report,
        "labels": label_summary,
        "rare_train_verbs": rare,
        "floor": floor,
        "shared_n": len(shared),
        "train_n": len(train),
        "val_n": len(val),
        "chosen": chosen,
        "word_grid": word_tune["grid"],
        "embedding_grid": emb_tune["grid"],
        "word_mlp_grid": word_mlp["grid"],
        "embedding_mlp_grid": emb_mlp["grid"],
        "scores": scores,
        "pairs": pd.concat(pairs, ignore_index=True),
    }


if __name__ == "__main__":
    out = run()
    print("shared", out["shared_n"], "train", out["train_n"], "val", out["val_n"], "floor", out["floor"])
    print(out["leakage"].to_string())
    print(out["labels"].to_string())
    print("rare train verbs")
    print(out["rare_train_verbs"].to_string())
    print(out["chosen"].to_string(index=False))
    print(out["scores"].to_string(index=False))
    print(out["pairs"].to_string(index=False))
