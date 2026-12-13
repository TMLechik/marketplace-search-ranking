import argparse
import hashlib
import math
import random
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from pack_submission import align_predictions, pack_submission

DATA = Path(__file__).resolve().parent / "data"
KEYS = ["search_id", "item_id"]
CATS = ["category", "location_id"]
BLOCKS = ["base", "search", "personal", "words", "chars", "idf", "repeat"]
FOLDS = {2: [0], 3: [0, 1], 4: [0, 1, 2]}
PARAMS = dict(
    loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition",
    iterations=600, depth=6, learning_rate=0.05, l2_leaf_reg=5,
    random_seed=42, task_type="CPU", thread_count=8,
    allow_writing_files=False, verbose=100,
)


def read_days(split):
    types = {
        "search_id": "category", "item_id": "string", "day": "int16",
        "query": "string", "title": "string", "category": "int32", "location_id": "int32",
    }
    if split == "train":
        types["target"] = "int8"

    df = pd.read_csv(DATA / f"{split}.csv.gz", dtype=types, keep_default_na=False, na_values=[""])
    assert df[KEYS + ["day"] + CATS].notna().all().all() and not df.duplicated(KEYS).any()
    assert df.groupby("search_id", observed=True)["day"].nunique().eq(1).all()
    assert df["pctr"].between(0, 1).all()
    if split == "train":
        assert set(df["target"].unique()) == {0, 1, 3}

    for col in df.select_dtypes(include="number"):
        if col not in ["pctr", "price", "item_age_days", "day", "target", *CATS]:
            df[col] = df[col].astype("float32")
    for col in ["query", "title"]:
        df[col] = df[col].fillna("")

    parts = {}
    for day, rows in df.groupby("day", sort=True).indices.items():
        frame = df.iloc[rows]
        frame = frame.sort_values(KEYS, ignore_index=True)
        frame["search_id"] = frame["search_id"].cat.remove_unused_categories()
        parts[int(day)] = frame
    return parts


def save_npz(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def ratio(x, y):
    return x / y.where(y != 0)


def base_features(df):
    out = {c: df[c] for c in ["day", "price", "item_age_days", "pctr", *CATS]}
    for c in ["price", "item_age_days", "pctr"]:
        out[f"log_{c}"] = np.log1p(df[c].astype("float64").clip(lower=0))
        out[f"missing_{c}"] = df[c].isna()
    for c in ["query", "title"]:
        out[f"missing_{c}"] = df[c].eq("")
    return out


def search_features(df):
    sid = df["search_id"]
    size = df.groupby("search_id", observed=True)["price"].transform("size")
    loc = df.groupby(["search_id", "location_id"], observed=True)["price"].transform("size")
    out = {
        "search_size": size, "loc_count": loc, "loc_share": loc / size,
        "loc_distinct": df.groupby("search_id", observed=True)["location_id"].transform("nunique"),
        "loc_day_share": df.groupby("location_id")["price"].transform("size") / len(df),
    }
    for c in ["price", "pctr", "item_age_days"]:
        x = df[c].astype("float64")
        group = x.groupby(sid, observed=True)
        mean = group.transform("mean")
        median = group.transform("median")
        maximum = group.transform("max")
        std = group.transform("std", ddof=0)
        out[f"{c}_rank"] = group.rank(method="average", pct=True)
        out[f"{c}_mean_gap"] = x - mean
        out[f"{c}_median_gap"] = x - median
        out[f"{c}_max_gap"] = x - maximum
        out[f"{c}_max_ratio"] = ratio(x, maximum)
        out[f"{c}_std"] = std
        out[f"{c}_z"] = ratio(x - mean, std).where(std.ne(0), 0)
        if c != "pctr":
            out[f"{c}_log_gap"] = np.log1p(x) - np.log1p(median)
    return out


def personal_features(df):
    out = {}
    for c in df.columns:
        if c.startswith(("user_", "price_vs_user_")):
            out[c] = df[c]
            out[f"missing_{c}"] = df[c].isna()
            if c.startswith("user_") and c.endswith("_7d"):
                out[f"log_{c}"] = np.log1p(df[c].clip(lower=0))

    item = df["user_item_views_7d"]
    category = df["user_logcat_views_7d"]
    total = df["user_views_7d"]
    median = df["user_logcat_median_view_price_7d"]
    out["seen_item"] = item.gt(0).astype("float32").where(item.notna())
    out["item_share_all"] = ratio(item, total)
    out["item_share_category"] = ratio(item, category)
    out["other_category_views"] = category - item
    out["item_recency"] = 1 / (1 + df["user_item_hours_since_view"])
    out["category_recency"] = 1 / (1 + df["user_logcat_hours_since_view"])
    out["history_price_gap"] = np.log1p(df["price"]) - np.log1p(median)
    out["history_price_distance"] = out["history_price_gap"].abs()
    out["history_price_ratio"] = ratio(df["price"], median)
    return out


def repeat_features(df):
    assert df["day"].nunique() == 1
    item = pd.factorize(df["item_id"], sort=False)[0]
    sid = df["search_id"]
    p = df["pctr"].astype("float64").clip(1e-7, 1 - 1e-7)
    logit = np.log(p) - np.log1p(-p)
    centered = logit - logit.groupby(sid, observed=True).transform("mean")
    count = logit.groupby(item).transform("size") - 1
    others = count.where(count > 0)
    out = {"other_shows": count, "single_show": count.eq(0)}

    for name, x in [("logit", logit), ("centered_logit", centered)]:
        group = x.groupby(item, sort=False)
        mean = group.transform("mean")
        maximum = group.transform("max")
        is_max = x.eq(maximum)
        unique_max = is_max & is_max.groupby(item).transform("sum").eq(1)
        second = x.mask(is_max).groupby(item).transform("max")
        other_max = maximum.where(~unique_max, second)
        other_mean = (group.transform("sum") - x) / others

        squared = (x - mean).pow(2)
        remaining = squared.groupby(item).transform("sum") - squared * (count + 1) / others
        other_std = np.sqrt((remaining / others).clip(lower=0)).mask(count.eq(1), 0)
        other_std = other_std.mask(other_std.lt(1e-10), 0)
        percentile = (group.rank(method="average") - 1) / others
        gap = x - other_mean

        out[name] = x
        out[f"{name}_other_mean"] = other_mean
        out[f"{name}_mean_gap"] = gap
        out[f"{name}_max_gap"] = x - other_max
        out[f"{name}_other_std"] = other_std
        out[f"{name}_percentile"] = percentile
        out[f"{name}_z"] = gap / other_std.where(other_std > 1e-6)
        out[f"{name}_gap_rank"] = gap.groupby(sid, observed=True).rank(pct=True)
    return out


token_re = re.compile(r"[^\W_]+")


@lru_cache(maxsize=32768)
def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(token_re.findall(text.replace("[скрыто]", " ")))


def char_counts(text):
    return Counter(text[i:i+n] for n in (3, 4, 5) for i in range(len(text) - n + 1))


@lru_cache(maxsize=4096)
def query_chars(text):
    return char_counts(text)


def lexical_pair(q, t):
    qw, tw = q.split(), t.split()
    a, b = set(qw), set(tw)
    lengths = (len(q), len(t), len(qw), len(tw), len(a), len(b))
    if not a or not b:
        return lengths + (math.nan,) * 6
    common = len(a & b)
    return lengths + (
        common, common / len(a | b), common / len(a), common / len(b),
        q == t, f" {q} " in f" {t} ",
    )


def char_pair(q, t):
    a, b = query_chars(q), char_counts(t)
    if not a or not b:
        return (math.nan,) * 5
    common = len(a.keys() & b.keys())
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    norm = math.sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values()))
    return dot / norm, common, common / len(a), common / len(b), common / (len(a) + len(b) - common)


def text_features(df, names, function, ranks):
    values = np.empty((len(df), len(names)), dtype="float32")
    for i, (q, t) in enumerate(zip(df["query"], df["title"])):
        values[i] = function(normalize(q), normalize(t))
    out = dict(zip(names, values.T))
    for col in ranks:
        x = pd.Series(out[col], index=df.index)
        out[f"{col}_rank"] = x.groupby(df["search_id"], observed=True).rank(pct=True)
    return out


def word_features(df):
    names = [
        "q_len", "t_len", "q_tokens", "t_tokens", "q_unique", "t_unique",
        "word_common", "word_jaccard", "word_q_cover", "word_t_cover", "exact_match", "phrase_match",
    ]
    return text_features(df, names, lexical_pair, ["word_jaccard", "word_q_cover"])


def char_features(df):
    names = ["char_cos", "char_common", "char_q_cover", "char_t_cover", "char_jaccard"]
    return text_features(df, names, char_pair, ["char_cos", "char_q_cover", "char_jaccard"])


def fit_idf(parts, history):
    seen = set()
    frequency = Counter()
    for day in sorted(history):
        df = parts[day]
        for item, title in zip(df["item_id"], df["title"]):
            if item in seen:
                continue
            words = normalize(title).split()
            if words:
                frequency.update(set(words))
                seen.add(item)

    assert seen
    n = len(seen)
    del seen
    weights = {w: 1 + math.log((n + 1) / (df + 1)) for w, df in frequency.items()}
    return weights, 1 + math.log(n + 1)


def weighted_pair(q, t, weights, unseen):
    a, b = Counter(q.split()), Counter(t.split())
    if not a or not b:
        return (math.nan,) * 4
    wa = {w: weights.get(w, unseen) for w in a}
    wb = {w: weights.get(w, unseen) for w in b}
    common = sum(wa[w] for w in a if w in b)
    qa, tb = sum(wa.values()), sum(wb.values())
    dot = sum(a[w] * b[w] * wa[w] ** 2 for w in a if w in b)
    norm_a = sum((a[w] * wa[w]) ** 2 for w in a)
    norm_b = sum((b[w] * wb[w]) ** 2 for w in b)
    return common / qa, common / tb, common / (qa + tb - common), dot / math.sqrt(norm_a * norm_b)


def idf_features(df, weights, unseen):
    names = ["idf_q_cover", "idf_t_cover", "idf_jaccard", "tfidf_cos"]
    return text_features(df, names, lambda q, t: weighted_pair(q, t, weights, unseen), names)


BUILDERS = {
    "base": base_features, "search": search_features, "personal": personal_features,
    "words": word_features, "chars": char_features, "repeat": repeat_features,
}


def save_block(path, values, n):
    arrays = {}
    for col, value in values.items():
        dtype = "int32" if col in CATS else "float32"
        arr = np.asarray(value, dtype=dtype)
        assert arr.shape == (n,) and not np.isinf(arr).any(), col
        arrays[col] = arr
    save_npz(path, **arrays)


def prepare_split(split, folder):
    parts = read_days(split)
    folder.mkdir(parents=True, exist_ok=True)
    for day, frame in parts.items():
        started = perf_counter()
        raw = frame.drop(columns="target", errors="ignore")
        for block, build in BUILDERS.items():
            path = folder / f"{block}_{day}.npz"
            if path.exists():
                continue
            save_block(path, build(raw), len(raw))
        keep = KEYS + ["query", "title"] + (["target"] if split == "train" else [])
        parts[day] = frame[keep].copy()
        del raw
        print(f"День {day} · {len(frame):,} строк · {perf_counter() - started:.1f} с", flush=True)
    return parts


def block_path(folder, block, day, history):
    if block == "idf":
        key = "_".join(map(str, history))
        return folder / f"idf_fit_{key}_day_{day}.npz"
    return folder / f"{block}_{day}.npz"


def prepare_idf(train_parts, history, datasets):
    pending = []
    for parts, folder, days in datasets:
        for day in days:
            path = block_path(folder, "idf", day, history)
            if not path.exists():
                pending.append((path, parts[day]))
    if pending:
        print("Обучающие дни IDF", history, flush=True)
        weights, unseen = fit_idf(train_parts, history)
        for path, frame in pending:
            save_block(path, idf_features(frame, weights, unseen), len(frame))


def feature_matrix(folder, selections, history):
    length = sum(mask.sum() for mask in selections.values())
    columns = {}
    offset = 0
    for day, mask in selections.items():
        end = offset + mask.sum()
        loaded = set()
        for block in BLOCKS:
            path = block_path(folder, block, day, history)
            with np.load(path, allow_pickle=False) as data:
                for col in data.files:
                    assert col not in loaded and col not in [*KEYS, "target", "query", "title"]
                    values = data[col]
                    assert values.shape == mask.shape
                    if offset == 0:
                        columns[col] = np.empty(length, dtype=values.dtype)
                    columns[col][offset:end] = values[mask]
                    loaded.add(col)
        assert loaded == set(columns)
        offset = end
    return pd.DataFrame(columns, copy=False)


def fit_ranker(train, folder, history):
    selections = {}
    targets, groups = [], []
    offset = 0
    for day in history:
        frame = train[day]
        by_search = frame.groupby("search_id", observed=True)["target"]
        mask = by_search.transform("min").ne(by_search.transform("max")).to_numpy()
        selections[day] = mask
        targets.append(frame["target"].to_numpy()[mask])
        codes, ids = pd.factorize(frame.loc[mask, "search_id"], sort=False)
        groups.append(codes + offset)
        offset += len(ids)

    X = feature_matrix(folder, selections, history)
    group_id = np.concatenate(groups)
    y = np.concatenate(targets)
    assert len(X) == len(y) == len(group_id) and np.all(group_id[1:] >= group_id[:-1])
    print(f"{len(X):,} показов · {offset:,} выдач · {X.shape[1]} признаков", flush=True)
    model = CatBoostRanker(**PARAMS, cat_features=[c for c in CATS if c in X])
    model.fit(X, y, group_id=group_id)
    return model


def predict_day(model, folder, day, n, history):
    X = feature_matrix(folder, {day: np.ones(n, dtype=bool)}, history)
    assert X.columns.tolist() == model.feature_names_
    scores = model.predict(X, thread_count=PARAMS["thread_count"])
    assert scores.shape == (n,) and np.isfinite(scores).all()
    return scores


def ndcg_at_10(frame, scores):
    assert len(frame) == len(scores) and np.isfinite(scores).all()
    data = frame[KEYS + ["target"]].copy()
    data["score"] = scores
    active = data.groupby("search_id", observed=True)["target"].transform("max").gt(0)
    data = data.loc[active]

    def dcg(column):
        ranked = data.sort_values(["search_id", column, "item_id"], ascending=[True, False, True])
        position = ranked.groupby("search_id", observed=True).cumcount() + 1
        gain = ranked["target"] / np.log2(position + 1)
        return gain.where(position <= 10, 0).groupby(ranked["search_id"], observed=True).sum()

    result = dcg("score") / dcg("target")
    assert result.between(0, 1 + 1e-12).all()
    return result


def validate(train, cache):
    results = []
    for day, history in FOLDS.items():
        prepare_idf(train, history, [(train, cache, history + [day])])
        model = fit_ranker(train, cache, history)
        scores = predict_day(model, cache, day, len(train[day]), history)
        metric = ndcg_at_10(train[day], scores)
        print(f"День {day} · {len(metric)} выдач · NDCG@10 = {metric.mean():.7f}")
        results.append(metric)
    total = pd.concat(results, ignore_index=True).mean()
    print(f"NDCG@10 = {total:.7f}")


def run_final(train, cache, output):
    history = sorted(train)
    test_dir = cache / f"test_{file_hash(DATA / 'test.csv.gz')}"
    test = prepare_split("test", test_dir)
    assert max(history) + 1 < min(test)
    prepare_idf(train, history, [(train, cache, history), (test, test_dir, sorted(test))])

    model = fit_ranker(train, cache, history)
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output / "ranker.cbm"))
    predictions = []
    for day, frame in test.items():
        part = frame[KEYS].astype("string")
        part["score"] = predict_day(model, test_dir, day, len(frame), history)
        predictions.append(part)

    keys = pd.read_csv(DATA / "test.csv.gz", usecols=KEYS, dtype="string", keep_default_na=False)
    submission = align_predictions(keys, pd.concat(predictions, ignore_index=True))
    csv_path = output / "submission.csv"
    txt_path = output / "submission-top10.txt"
    submission.to_csv(csv_path, index=False)
    saved = pd.read_csv(csv_path, dtype={k: "string" for k in KEYS}, float_precision="round_trip", keep_default_na=False)
    np.testing.assert_array_equal(saved["score"].to_numpy(), submission["score"].to_numpy())
    txt_path.write_text(pack_submission(align_predictions(keys, saved)), encoding="ascii")
    print(csv_path, txt_path, sep="\n")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description="Ранжирование объявлений")
    parser.add_argument("--validate", action="store_true", help="Только временная валидация")
    args = parser.parse_args()
    random.seed(PARAMS["random_seed"])
    np.random.seed(PARAMS["random_seed"])

    cache = DATA / "cache" / file_hash(Path(__file__)) / file_hash(DATA / "train.csv.gz")
    train = prepare_split("train", cache)
    if args.validate:
        validate(train, cache)
    else:
        run_final(train, cache, DATA.parent / "submissions" / "final_cpu")


if __name__ == "__main__":
    main()
