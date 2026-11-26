"""Препоръчва рецепти според въведени съставки и теми."""
import argparse
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def recommend(query, recipes, vectorizer, recipe_vectors):
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, recipe_vectors)[0]
    ranked = sorted(zip(recipes, scores), key=lambda pair: -pair[1])
    return [(recipe, score) for recipe, score in ranked if score > 0][:3]


def main():
    parser = argparse.ArgumentParser(description="Намери рецепти по съставки и теми.")
    parser.add_argument("query", nargs="*", help="Например: пиле ориз")
    args = parser.parse_args()
    with Path(__file__).with_name("data.csv").open(encoding="utf-8", newline="") as file:
        recipes = list(csv.DictReader(file))

    vectorizer = TfidfVectorizer()
    recipe_vectors = vectorizer.fit_transform(
        [f"{recipe['ingredients']} {recipe['tags']}" for recipe in recipes]
    )
    query = " ".join(args.query) if args.query else input(
        "Въведи съставки или тема (например: пиле ориз): "
    )
    if not query.strip():
        print("Въведи поне една съставка или тема.")
        return

    matches = recommend(query, recipes, vectorizer, recipe_vectors)
    if not matches:
        print("Няма съвпадения. Опитай с „пиле“, „салата“ или „десерт“.")
        return

    analyzer = vectorizer.build_analyzer()
    query_words = set(analyzer(query))
    for rank, (recipe, score) in enumerate(matches, start=1):
        words = analyzer(f"{recipe['ingredients']} {recipe['tags']}")
        matched = ", ".join(sorted(query_words.intersection(words)))
        print(f"\n{rank}. {recipe['title']} · сходство {score:.3f}")
        print(f"   Съвпадения: {matched}")
        print(f"   Съставки: {recipe['ingredients']}")
        print(f"   Приготвяне: {recipe['method']}")


if __name__ == "__main__":
    main()
