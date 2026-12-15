"""Inference from a pinned Lab 2 model. No pickle or student code execution."""

import json
import math
from hashlib import sha256
from pathlib import Path

from lab2.corpus import read_pairs
from lab2.experiment import _fit_tfidf
from lab2.pairs import FEATURE_NAMES, build_pair_score, evaluate, feature_vector
from lab2.tokenizer import TokenAnalyzer

ARTIFACT = Path("artifacts/lab2/experiment.json")
CORPUS = Path("data/corpus.jsonl")
MODEL_HASH = "f54546e118ca53a285bb501152819598285980de756834eb203c4054cccf0024"
DATA_HASH = "e6d0360b824d75196f32a43e51081460586ae6c93da91a74e52b50ba40e6abe8"
SEED = 20261204
THRESHOLD = 0.5


class InvalidArtifact(ValueError):
    pass


class PairModel:
    def __init__(self, path=ARTIFACT, corpus=CORPUS):
        raw = Path(path).read_bytes()
        config = json.loads(raw)
        model = config["model"]
        if tuple(model["feature_names"]) != FEATURE_NAMES:
            raise InvalidArtifact("feature_schema")
        if config["seed"] != SEED or sha256(raw).hexdigest() != MODEL_HASH:
            raise InvalidArtifact("stale_artifact")
        if sha256(Path(corpus).read_bytes()).hexdigest() != DATA_HASH:
            raise InvalidArtifact("corpus_changed")
        self.weights = model["coefficients"]
        self.bias = model["intercept"]
        self.tokens = TokenAnalyzer(config["config"]["allowed_templates"])
        self.tfidf = _fit_tfidf(lambda: read_pairs(corpus), self.tokens)
        self.reference = next(
            p for p in read_pairs(corpus) if p.pair_id == "pair-F01-base-exact"
        )

    def score(self, pair):
        return build_pair_score(pair, self.tokens, self.tfidf)

    def probability(self, row):
        z = self.bias + sum(
            w * x for w, x in zip(self.weights, feature_vector(row), strict=True)
        )
        return 1 / (1 + math.exp(-z))

    def compare(self, submission):
        # The second side is always a synthetic reference, never another user's work.
        pair = self.reference.model_copy(
            update=dict(
                code_1=submission.content.code,
                submission_id_1=submission.submission_id,
                student_id_1=submission.student_id,
            )
        )
        row = self.score(pair)
        return row, self.probability(row)


def benchmark():
    model = PairModel()
    rows = [model.score(p) for p in read_pairs(CORPUS) if p.split == "test"]
    original = json.loads(ARTIFACT.read_text())
    assert sorted(r.pair_id for r in rows) == sorted(original["test_pair_ids"])
    result = {"seed": SEED, "lab2": original["model_test"]}
    for threshold in (THRESHOLD, 0.83):
        flags = [model.probability(row) >= threshold for row in rows]
        result[str(threshold)] = evaluate(rows, predictions=flags).as_dict()
    return result


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
