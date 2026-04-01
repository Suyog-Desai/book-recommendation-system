# Book Recommendation System

A collaborative filtering-based recommendation engine built on the Book-Crossings dataset. Given a user, it finds the 10 most similar users based on rating patterns and recommends 5 books they haven't read yet.

---

## Why I Built This

Recommendation systems are everywhere — Netflix, Spotify, Amazon — but most tutorials stop at the concept level. I wanted to actually build one end-to-end on a real, messy, large-scale dataset and handle the challenges that come with it: sparse matrices, memory constraints, and cold-start users.

---

## Dataset

**Source:** [Book-Crossings Dataset on Kaggle](https://www.kaggle.com/datasets/somnambwl/bookcrossing-dataset)

Two files matter here:
- `Books.csv` — book metadata (title, author, ISBN)
- `Ratings.csv` — user ratings on a 0–10 scale

The scale of it: 270,000+ books, 1M+ ratings, and an extremely sparse user-book matrix. Most users have rated only a handful of books, which makes this a genuinely hard recommendation problem.

---

## How It Works

The core approach is **user-based collaborative filtering with cosine similarity**.

**Step 1 — Build the user-book matrix**

User IDs and ISBNs are factorized into numeric indices. A sparse matrix is constructed using SciPy's `coo_matrix` where rows are users, columns are books, and values are ratings. Sparse format is critical here — a dense matrix at this scale would be unusable.

**Step 2 — Compute user similarity**

Cosine similarity between all users is computed using scikit-learn's `cosine_similarity()`. This captures how similar two users' rating patterns are, regardless of scale.

**Step 3 — Find top-K neighbors**

For each target user, retrieve the 10 most similar users (K=10).

**Step 4 — Generate recommendations**

Books rated by similar users that the target user hasn't read are collected. A weighted average score is calculated for each candidate book:

```
r_hat(u, b) = Σ sim(u,v) * r(v,b) / Σ sim(u,v)
```

Top 5 books by estimated score are recommended.

**Step 5 — Output**

Results are saved to `Book-recommendations.csv` with columns: `User_ID`, `Book_ID`, `Title`, `Score`.

---

## Tech Stack

| Library | What it's used for |
|---------|-------------------|
| Python | Core language |
| Pandas | Data loading, cleaning, factorization |
| NumPy | Numerical operations and array handling |
| SciPy | Sparse matrix construction (`coo_matrix`) |
| scikit-learn | Cosine similarity computation |

---

## Project Structure

```
book-recommendation-system/
├── Book_Recommendation_System.ipynb   # Main notebook
├── data/
│   ├── Books.csv                      # Book metadata
│   └── Ratings.csv                    # User ratings
├── output/
│   └── Book-recommendations.csv       # Generated recommendations
└── README.md
```

---

## A Few Things Worth Noting

- The rating matrix is extremely sparse — efficient storage and retrieval using SciPy's sparse formats was non-negotiable at this scale
- Users with no rating history can still receive recommendations based on similar users, partially addressing the cold-start problem
- LIBSVM format is used to export the matrix to reduce memory footprint
- The placeholder `y=0` vector in the LIBSVM export is just a format requirement — it plays no role in the actual analysis

---

## What I'd Do Differently / Next Steps

- Add content-based filtering on book metadata (genre, author) to build a hybrid model
- Explore matrix factorization approaches like SVD or ALS for better handling of sparse data
- Incorporate user demographic and book genre metadata to improve recommendation quality
- Evaluate using precision@K and recall@K metrics rather than just score ranking

---

## Author

**Suyog Desai** — [GitHub](https://github.com/Suyog-Desai) · [LinkedIn](https://linkedin.com/in/suyog-desai) · [Portfolio](https://suyogdesai.framer.website)
