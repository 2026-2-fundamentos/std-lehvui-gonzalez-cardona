import json

import pandas as pd

from pathlib import Path
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import CountVectorizer


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"


def main() -> tuple:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "scopus_abstracts.csv.gz")
    texts = frame["abstract"].fillna("").astype(str).tolist()

    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=TOKEN_PATTERN,
        min_df=2,
    )
    matrix = vectorizer.fit_transform(texts)

    save_npz(SUBMISSION_DIR / "document_term_matrix.npz", matrix)

    terms = vectorizer.get_feature_names_out()
    vocabulary = pd.DataFrame(
        {
            "index": range(len(terms)),
            "term": terms,
        }
    )
    vocabulary.to_csv(SUBMISSION_DIR / "vocabulary.csv", index=False)

    analyzer = vectorizer.build_analyzer()
    tokenized = pd.DataFrame(
        {
            "scopus_record_id": frame["scopus_record_id"],
            "tokens": [" ".join(analyzer(text)) for text in texts],
        }
    )
    tokenized.to_csv(SUBMISSION_DIR / "tokenized_abstracts.csv", index=False)

    metadata = {
        "n_documents": int(matrix.shape[0]),
        "n_features": int(matrix.shape[1]),
        "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "nnz": int(matrix.nnz),
        "lowercase": True,
        "stop_words": "english",
        "token_pattern": TOKEN_PATTERN,
        "min_df": 2,
    }
    (SUBMISSION_DIR / "matrix_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return matrix, vocabulary, tokenized, metadata
