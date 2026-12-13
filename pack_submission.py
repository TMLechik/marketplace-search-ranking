"""Упаковать полный CSV прогнозов в компактный текст для Stepik."""
import argparse
import base64
import hashlib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATE_KEY = ["search_id", "item_id"]
HEADER = "BOOTCAMP-TOP10-1"
CUTOFF = 10
INDEX_DTYPES = {"B": "u1", "H": "<u2", "I": "<u4"}


def index_format(largest_search):
    if largest_search <= 256:
        return "B"
    if largest_search <= 65536:
        return "H"
    return "I"


def encode_submission(test_id, indices):
    encoded = base64.b64encode(zlib.compress(indices, level=9)).decode("ascii")
    return f"{HEADER}\n{test_id}\n{encoded}\n"


def test_fingerprint(candidates):
    digest = hashlib.sha256()
    for search_id, item_id in candidates[CANDIDATE_KEY].itertuples(index=False, name=None):
        digest.update(f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode("utf-8"))
    return digest.hexdigest()


def pack_submission(candidates):
    candidates = candidates.sort_values(CANDIDATE_KEY)
    searches = candidates.groupby("search_id", sort=False)
    group_sizes = searches.size().to_numpy()
    candidates["item_position"] = searches.cumcount()
    test_id = test_fingerprint(candidates)

    ranked = candidates.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    in_top = ranked.groupby("search_id", sort=False).cumcount().lt(CUTOFF)
    dtype = INDEX_DTYPES[index_format(group_sizes.max())]
    indices = ranked.loc[in_top, "item_position"].to_numpy(dtype=dtype)
    return encode_submission(test_id, indices.tobytes())


def align_predictions(test_keys, predictions):
    if list(predictions.columns).count("score") != 1 or set(predictions.columns) != {*CANDIDATE_KEY, "score"} or len(predictions.columns) != 3:
        raise ValueError("Ожидаются ровно три колонки: search_id,item_id,score")
    for frame in (test_keys, predictions):
        if frame.empty or frame[CANDIDATE_KEY].isna().any().any() or frame[CANDIDATE_KEY].eq("").any().any():
            raise ValueError("Ожидаются непустые идентификаторы")
        if frame.duplicated(CANDIDATE_KEY).any():
            raise ValueError("Пара search_id,item_id повторяется")
    numeric = pd.to_numeric(predictions["score"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(numeric).all():
        raise ValueError("Каждый score должен быть конечным числом")
    if len(predictions) != len(test_keys):
        raise ValueError("Число пар в ответе отличается от test")
    merged = test_keys[CANDIDATE_KEY].merge(predictions.assign(score=numeric), on=CANDIDATE_KEY,
                                            how="left", sort=False, validate="one_to_one")
    if merged.score.isna().any():
        raise ValueError("Наборы пар в test и ответе различаются")
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    types = {name: "string" for name in CANDIDATE_KEY}
    try:
        keys = pd.read_csv(args.candidates, usecols=CANDIDATE_KEY, dtype=types, keep_default_na=False)
        scores = pd.read_csv(args.submission, dtype=types, keep_default_na=False, float_precision="round_trip")
        compact = pack_submission(align_predictions(keys, scores))
        with args.output.open("x", encoding="ascii") as output:
            output.write(compact)
    except (ValueError, OSError, EOFError) as error:
        parser.exit(1, f"Ошибка упаковки: {error}\n")
    print(f"{args.output} — {len(compact):,} байт")


if __name__ == "__main__":
    main()
