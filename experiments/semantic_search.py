"""Compare literal and paraphrased queries on a tiny corpus outside the graded splits."""

import argparse
from statistics import median
from time import perf_counter

from document_search.indexing.embedder import MODEL_NAME, E5Embedder
from document_search.indexing.index import VectorIndex
from document_search.models import Chunk

PASSAGES = {
    "delete": "В Git удалить локальную ветку после слияния можно командой git branch -d.",
    "create": "Чтобы создать ветку и перейти на неё, выполните git switch -c.",
    "garden": "В саду можно удалить сухую ветку яблони секатором.",
    "clone": "Команда git clone копирует удалённый репозиторий на компьютер.",
    "pie": "Для яблочного пирога нарежьте фрукты и приготовьте тесто.",
}
QUERIES = [
    ("Как удалить локальную ветку в Git?", "delete"),
    ("Как убрать ветку, работу над которой уже влили в основную?", "delete"),
    ("Чем удалить сломанную ветку в саду?", "garden"),
    ("Как скачать проект с сервера на компьютер?", "clone"),
    ("Как создать ветку в Git?", "create"),
]


def run(method: str, offline: bool) -> None:
    texts = list(PASSAGES.values())
    start = perf_counter()
    if method == "e5":
        encoder = E5Embedder(offline=offline)
        tokens = encoder.model.tokenizer
        counts = [len(tokens.encode(text, add_special_tokens=False)) for text in texts]
        encode_query = encoder.encode_query
        print(f"Encoder: {MODEL_NAME} (CPU)")
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer().fit(texts)
        tokenize = vectorizer.build_analyzer()
        counts = [len(tokenize(text)) for text in texts]

        def encode_query(query):
            return vectorizer.transform([query]).toarray()[0]

        print("Encoder: word TF-IDF (lexical control)")

    chunks = [
        Chunk(chunk_id=key, text=text, section_tokens={key: count})
        for (key, text), count in zip(PASSAGES.items(), counts, strict=True)
    ]
    ready = perf_counter()
    if method == "e5":
        index = VectorIndex.build(chunks, encoder)
    else:
        index = VectorIndex(chunks, vectorizer.transform(texts).toarray())
    built = perf_counter()
    print(f"Setup: {ready - start:.2f} s. Indexing: {(built - ready) * 1000:.2f} ms.")
    print(f"Index shape: {index.embeddings.shape}")
    for key, text in PASSAGES.items():
        print(f"{key:>8}  {text}")

    elapsed = []
    correct = 0
    print("\n" + " ".join(f"{key:>8}" for key in PASSAGES) + "  Query")
    for query, expected in QUERIES:
        start = perf_counter()
        scores = index.scores(encode_query(query))
        elapsed.append(perf_counter() - start)
        winners = [
            key for key, value in zip(PASSAGES, scores, strict=True) if value == scores.max()
        ]
        correct += winners == [expected]
        print(" ".join(f"{value:8.4f}" for value in scores), f" {query}")
        print(f"  Expected: {expected}. Top: {', '.join(winners)}.")

    print(f"Unique correct top results: {correct}/{len(QUERIES)}.")
    print(f"Median query time (encoding + scoring): {median(elapsed) * 1000:.3f} ms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("e5", "tfidf"), default="e5")
    parser.add_argument("--offline", action="store_true", help="Load E5 from the local cache only.")
    args = parser.parse_args()
    try:
        run(args.method, args.offline)
    except OSError as error:
        parser.exit(1, f"Experiment failed: {error}\n")
