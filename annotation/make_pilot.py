import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
OUT = Path("annotation")
SEED = 42
N_PER_CLASS = {"positive": 7, "negative": 8, "neutral": 7, "ambiguous": 8}   # 30 comments

emotions = [line.strip() for line in open(DATA / "emotions.txt") if line.strip()]
mapping = json.load(open(DATA / "sentiment_mapping.json"))
group_of = {e: g for g, es in mapping.items() for e in es}
group_of["neutral"] = "neutral"


def load(name):
    df = pd.read_csv(DATA / f"{name}.tsv", sep="\t", header=None, names=["text", "emotion_ids", "id"],
                     quoting=3, keep_default_na=False)
    groups = df.emotion_ids.apply(lambda s: {group_of[emotions[int(i)]] for i in s.split(",")})
    # label = sentiment group of the comment, empty if its emotions come from different groups
    df["label"] = groups.apply(lambda g: next(iter(g)) if len(g) == 1 else None)
    return df


def prepare(train_raw, other_raw):
    train = train_raw[train_raw.label.notna()].drop_duplicates("text")
    other = other_raw[other_raw.label.notna()].drop_duplicates("text")
    other = other[~other.text.isin(train.text)]
    return train.reset_index(drop=True), other.reset_index(drop=True)


# dev comments with the consensus label (same cleaning as in deliverable 1)
train, dev = prepare(load("train"), load("dev"))

# one row per rater and comment in the raw files
raw = pd.concat([pd.read_csv(DATA / "full_dataset" / f"goemotions_{i}.csv") for i in (1, 2, 3)])
raw = raw[raw.id.isin(dev.id)]


def rater_label(flags):
    # sentiment group of one rater's emotions, "mixed" if the emotions come from different groups
    groups = {group_of[e] for e, v in zip(emotions, flags) if v == 1}
    if len(groups) == 1:
        return next(iter(groups))
    return "mixed" if groups else "none"


raw["rater_label"] = [rater_label(f) for f in raw[emotions].values]
per_item = raw.groupby("id").rater_label.agg(list).rename("rater_labels").reset_index()
items = dev.merge(per_item, on="id")
items["n_raters"] = items.rater_labels.apply(len)
items["unanimous"] = items.rater_labels.apply(lambda r: len(set(r)) == 1)
items = items[items.n_raters >= 3]
print("dev comments with at least 3 raters:", len(items))

# for every class: about half comments where all raters agree, half where they do not
rng = np.random.RandomState(SEED)
chosen = []
for cls, n in N_PER_CLASS.items():
    pool = items[items.label == cls]
    easy, hard = pool[pool.unanimous], pool[~pool.unanimous]
    n_easy = min(n // 2, len(easy))
    pick = [easy.sample(n_easy, random_state=SEED)]
    pick.append(hard.sample(min(n - n_easy, len(hard)), random_state=SEED))
    chosen.append(pd.concat(pick))
chosen = pd.concat(chosen).sample(frac=1, random_state=SEED).reset_index(drop=True)   # shuffle the order
chosen["example_id"] = ["c%02d" % (i + 1) for i in range(len(chosen))]

# what the annotators see (no labels)
chosen[["example_id", "text"]].to_csv(OUT / "pilot_items.csv", index=False)
# the same comments with an empty label column, for the sheet/form of the other annotators
chosen.assign(label="")[["example_id", "text", "label"]].to_csv(OUT / "sheet_items.csv", index=False)
# the reference labels and the original raters, kept in a separate file
ref = chosen.rename(columns={"label": "reference_label", "id": "reddit_id"})
ref["rater_labels"] = ref.rater_labels.apply(lambda r: "|".join(r))
ref[["example_id", "reddit_id", "reference_label", "n_raters", "rater_labels", "unanimous"]].to_csv(OUT / "reference_labels.csv", index=False)

print(chosen.label.value_counts().to_string())
print("all raters agree on", int(chosen.unanimous.sum()), "of", len(chosen), "comments")