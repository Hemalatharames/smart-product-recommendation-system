from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import process  

app = Flask(__name__)

def load_products():
    df = pd.read_csv("products_cleaned.csv")  
    products = []
    for _, row in df.iterrows():
        products.append({
            "id": int(row["id"]),
            "name": row["name"],
            "description": row["description"],
            "reviews": row["reviews"].split(";") if pd.notna(row["reviews"]) else []
        })
    return products
products = load_products()

def get_similarity_matrix():
    corpus = []
    for p in products:
        text = p["name"] + " " + p["description"] + " " + " ".join(p["reviews"])
        corpus.append(text)
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(corpus)
    return cosine_similarity(vectors), vectorizer, vectors
similarity_matrix, vectorizer, product_vectors = get_similarity_matrix()

def autocorrect_query(query, product_names):
    match, score, _ = process.extractOne(query, product_names)
    return match if score > 70 else query  


@app.route("/")
def index():
    return render_template("index.html", products=products)


@app.route("/product/<int:product_id>", methods=["GET", "POST"])
def product_page(product_id):
    product = next((p for p in products if p["id"] == product_id), None)
    if not product:
        return "Product not found", 404
    if request.method == "POST":
        new_review = request.form.get("review")
        if new_review:
            product["reviews"].append(new_review)
            df = pd.read_csv("products.csv")
            idx = df.index[df["id"] == product_id][0]
            if pd.isna(df.at[idx, "reviews"]):
                df.at[idx, "reviews"] = new_review
            else:
                df.at[idx, "reviews"] += ";" + new_review
            df.to_csv("products.csv", index=False)
            global similarity_matrix, vectorizer, product_vectors
            similarity_matrix, vectorizer, product_vectors = get_similarity_matrix()
    product_index = products.index(product)
    sim_scores = list(enumerate(similarity_matrix[product_index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:4]
    recommendations = [products[i] for i, _ in sim_scores]
    return render_template("product.html", product=product, recommendations=recommendations)


@app.route("/search", methods=["POST"])
def search():
    query = request.form.get("query", "").strip().lower()
    if not query:
        return redirect(url_for("index"))
    product_names = [p["name"].lower() for p in products]
    corrected_query = autocorrect_query(query, product_names)
    print(f"Original: {query} → Corrected: {corrected_query}")
    query_vec = vectorizer.transform([corrected_query])
    sim_scores = cosine_similarity(query_vec, product_vectors).flatten()
    ranked_products = []
    for i, score in enumerate(sim_scores):
        name = products[i]["name"].lower()
        name_boost = 0.5 if all(word in name for word in corrected_query.split()) else 0
        final_score = score + name_boost
        ranked_products.append((i, final_score))
    ranked_products = sorted(ranked_products, key=lambda x: x[1], reverse=True)
    filtered = [products[i] for i, score in ranked_products if score > 0.1]
    if not filtered:
        return render_template("no_results.html", query=corrected_query)
    return render_template("index.html", products=filtered)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
