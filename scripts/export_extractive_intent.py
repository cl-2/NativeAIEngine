"""Export the fixed phone intent classifier and extractive slot model for device evaluation.

Run with Python containing numpy, scikit-learn and threadpoolctl. The binary
contains learned coefficients only. Frozen/dev IDs and exact normalized texts
are excluded before training. See performance/mnn-intent-quality/findings.md.
"""
import json
from pathlib import Path
import random
import unicodedata

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import intent_gguf_eval as intent

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".local/models/intent-extractive"
FEATURE_COUNT = 2**18


def training_rows(folder):
    frozen = json.loads((folder / "intent_baseline_v1.json").read_text(encoding="utf-8-sig"))["samples"]
    dataset = intent.load_dataset(str(folder / "intent_recognition_intelligent_phone_dataset.json"))
    excluded_ids = {row["id"] for row in frozen}
    excluded_texts = {intent.norm_value(row["utterance"]) for row in frozen}
    remaining = [row for row in dataset if row["id"] not in excluded_ids
                 and intent.norm_value(row["utterance"]) not in excluded_texts]

    # Reproduce the independent 72-example development split used to choose thresholds.
    rng = random.Random(161215)
    for has_args in (False, True):
        candidates = [row for row in remaining if bool(row["gold_args"]) == has_args]
        rng.shuffle(candidates)
        categories = set()
        for row in candidates:
            category = row["gold_category"]
            if category in categories:
                continue
            categories.add(category)
            excluded_ids.add(row["id"])
            excluded_texts.add(intent.norm_value(row["utterance"]))
            if len(categories) == 36:
                break
    return [row for row in remaining if row["id"] not in excluded_ids
            and intent.norm_value(row["utterance"]) not in excluded_texts]


def surface(raw):
    return "".join(
        normalized
        for char in raw
        for normalized in unicodedata.normalize("NFKC", char).lower()
        if not normalized.isspace()
    )

def signature(char):
    if char.isdigit():
        return "D"
    if char.isascii() and char.isalpha():
        return "A"
    if unicodedata.category(char).startswith("P"):
        return "P"
    return char if char in "^$" else "C"

def token_features(text, position, category, slot):
    padded = "^^^" + text + "$$$"
    at = position + 3
    context = [(f"C{offset}", padded[at + offset]) for offset in range(-3, 4)]
    context += [(f"L{width}", padded[at - width:at]) for width in (2, 3)]
    context += [(f"R{width}", padded[at + 1:at + 1 + width]) for width in (2, 3)]
    context += [
        ("B", padded[at - 1:at + 1]), ("F", padded[at:at + 2]),
        ("T", "".join(signature(char) for char in padded[at - 1:at + 2])),
        ("P", str(min(4, position))), ("E", str(min(4, len(text) - position - 1))),
    ]
    for name, value in context:
        key = f"{name}={value}"
        yield key
        yield f"{slot}|{key}"
        yield f"{category}|{slot}|{key}"
    yield f"slot={slot}"
    yield f"category={category}|{slot}"

def presence_features(text, category, slot):
    yield f"slot={slot}"
    yield f"category={category}|{slot}"
    for width in (1, 2, 3):
        grams = {text[i:i + width] for i in range(len(text) - width + 1)}
        for gram in grams:
            yield gram
            yield f"{slot}|{gram}"
            if width < 3:
                yield f"{category}|{slot}|{gram}"



def fit_slots(train, schema):
    token_data, token_labels = [], []
    presence_data, presence_labels = [], []
    for row in train:
        category = row["gold_category"]
        text = surface(row["utterance"])
        for slot in schema[category]:
            value = intent.norm_value(row["gold_args"].get(slot, ""))
            begin = text.find(value) if value else -1
            if value and begin < 0:
                continue
            presence_data.append((text, category, slot))
            presence_labels.append(int(begin >= 0))
            labels = ["O"] * len(text)
            if begin >= 0:
                labels[begin:begin + len(value)] = (
                    ["S"] if len(value) == 1 else ["B"] + ["I"] * (len(value) - 2) + ["E"]
                )
            token_data.extend((text, i, category, slot) for i in range(len(text)))
            token_labels.extend(labels)

    hasher = FeatureHasher(n_features=FEATURE_COUNT, input_type="string", alternate_sign=False)

    def fit(features, rows, labels):
        model = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=26, tol=1e-3,
                              average=True, class_weight="balanced", random_state=1215)
        with threadpool_limits(limits=4):
            model.fit(hasher.transform(features(*row) for row in rows), labels)
        return model

    return fit(token_features, token_data, token_labels), fit(presence_features, presence_data, presence_labels)


def main():
    folder = ROOT / "testdata/xingchen"
    schema = {row["category"]: row["args"] for row in intent.load_schema(str(folder / "intent_schema_phone.json"))}
    train = training_rows(folder)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform(row["utterance"] for row in train)
    classifier = LinearSVC(C=2, class_weight="balanced", random_state=1215)
    classifier.fit(matrix, [row["gold_category"] for row in train])
    boundary, presence = fit_slots(train, schema)
    metadata = {
        "version": 1, "trainingCount": len(train), "classes": classifier.classes_.tolist(),
        "slots": [sorted(set(schema[category])) for category in classifier.classes_],
        "terms": vectorizer.get_feature_names_out().tolist(),
        "featureCount": FEATURE_COUNT,
    }
    # Feature-major storage keeps per-feature class weights contiguous on device.
    coefficients = (
        vectorizer.idf_, classifier.intercept_, classifier.coef_.T,
        boundary.intercept_, boundary.coef_.T, presence.intercept_, presence.coef_.T,
    )
    if boundary.classes_.tolist() != ["B", "E", "I", "O", "S"] or presence.classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected slot label order")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "model.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    with (OUTPUT / "weights.f32").open("wb") as destination:
        for array in coefficients:
            np.asarray(array, dtype="<f4", order="C").tofile(destination)
    print(f"Exported {len(train)} training examples, {len(metadata['classes'])} classes to {OUTPUT}")


if __name__ == "__main__":
    main()
