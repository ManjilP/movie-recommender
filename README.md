# 🎬 CineMatch – AI Movie Recommendation App

> Pick a movie you love → discover five you'll watch next, powered by **Cosine Similarity**.

---

## 📌 What is a Movie Recommendation System?

A **recommendation system** is software that suggests items you're likely to enjoy based on patterns and similarities.

**How ours works (in plain English):**
1. Every movie is described by its genres, plot keywords, cast, and director.
2. We convert those words into numbers (vectors) using a technique called **Count Vectorizer**.
3. We measure how "close" two movies are using **Cosine Similarity** — like checking the angle between two arrows. If they point in the same direction, they're similar!
4. The 5 closest movies to your pick are your recommendations.

---

## 📁 Folder Structure

```
movie-recommender/
│
├── app.py                 ← Main Streamlit app (the web interface + logic)
├── create_dataset.py      ← Script that generates movies.csv
├── movies.csv             ← Auto-generated movie dataset (65 movies)
├── requirements.txt       ← Python libraries needed
└── README.md              ← This file
```

---

## ⚙️ Installation (Step by Step)

### Step 1 – Make sure Python is installed
```bash
python --version
# Should print Python 3.8 or higher
```

### Step 2 – Install the required libraries
```bash
python -m pip install -r requirements.txt
```

This installs:
| Library | What it does |
|---|---|
| `streamlit` | Builds the interactive web interface |
| `pandas` | Loads and manages the movie dataset |
| `scikit-learn` | Provides CountVectorizer and cosine_similarity |
| `numpy` | Math helper (used internally) |

### Step 3 – Generate the dataset
```bash
python create_dataset.py
# Creates movies.csv with 65 popular movies
```

### Step 4 – Launch the app
```bash
python -m streamlit run app.py
```

Open your browser at **http://localhost:8501** 🎉

---

## 🧠 How the Code Works

### 1. Loading Data (`load_data`)
```python
df = pd.read_csv("movies.csv")
```
Pandas reads the CSV file into a table (called a DataFrame).

### 2. Preprocessing (`preprocess`)
```python
df["tags"] = genres + " " + keywords + " " + cast + " " + director + " " + overview
```
We combine all the important text columns into one big string called `tags`.
This string represents each movie's "fingerprint".

### 3. Vectorization
```python
cv = CountVectorizer(max_features=5000, stop_words="english")
matrix = cv.fit_transform(df["tags"])
```
CountVectorizer turns text into numbers.
- `max_features=5000` → keep the 5000 most important words
- `stop_words="english"` → ignore common words like "the", "a", "is"

### 4. Cosine Similarity
```python
similarity = cosine_similarity(matrix)
```
This creates a 65×65 grid where every cell `[i][j]` stores how similar movie `i` is to movie `j`.
A score of **1.0** = identical. **0.0** = nothing in common.

### 5. Getting Recommendations
```python
scores = list(enumerate(similarity[idx]))
sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)
top5 = sorted_scores[1:6]   # skip index 0 (the movie itself)
```
Sort all scores for our chosen movie → take the top 5 (skipping itself).

---

## 🎨 Features

- 🔍 **Smart dropdown** – search through 65 curated movies
- 🎯 **Match % display** – see exactly how similar each recommendation is
- 🏷️ **Genre badges** – color-coded genre tags on every card
- ⭐ **Star ratings** – IMDb-style rating display
- 🖼️ **Movie posters** – loaded directly from TMDB's public image CDN
- 🌙 **Dark premium UI** – custom CSS with gradients and animations

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3 | Core programming language |
| Streamlit | Web app framework |
| Pandas | Data loading and manipulation |
| Scikit-learn | Machine learning (CountVectorizer, cosine_similarity) |
| NumPy | Numerical computing |
| TMDB Image CDN | Movie poster images |

---

## 🚀 Deploy to Streamlit Cloud (Free!)

1. Push this project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select your repo and set **Main file = app.py**
5. Click **Deploy** – your app is live in minutes!

---

## 📊 Dataset

The dataset (`movies.csv`) contains **65 hand-curated popular movies** with:

| Column | Description |
|---|---|
| `title` | Movie name |
| `genres` | Pipe-separated genres (e.g. `Action\|Drama`) |
| `overview` | Short plot description |
| `keywords` | Important thematic keywords |
| `cast` | Main actors (pipe-separated) |
| `director` | Director's name |
| `year` | Release year |
| `rating` | IMDb rating out of 10 |
| `poster_path` | TMDB poster image path |

---

*Built with ❤️ using Python + Streamlit*
