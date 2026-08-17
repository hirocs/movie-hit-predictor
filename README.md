# Movie Hit/Flop Predictor with Explainability

A machine learning project that predicts whether a movie will be a box-office "Hit" or "Flop," explains *why* using SHAP, and answers natural-language follow-up questions through a local LLM agent.

This project follows on from a smaller first project ([spiderman-box-office-analysis](https://github.com/hirocs/spiderman-box-office-analysis)), scaled up from a 10-row dataset to a full 4,800+ movie dataset, and extended with model training, explainability, and an agent layer.

## What it does

1. **Cleans** a real-world, messy dataset (nested JSON columns, missing values)
2. **Engineers features** from genres, release timing, budget, popularity, and runtime
3. **Trains** a Random Forest classifier to predict Hit vs. Flop
4. **Explains** individual predictions using SHAP (SHapley Additive exPlanations)
5. **Answers questions in plain English** via a local LLM agent (Ollama + Llama 3.2) that reasons over the SHAP output

## Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (Kaggle) — 4,803 movies with budget, revenue, genres, cast, crew, release date, popularity, and more.

**Note:** the dataset itself is not included in this repo (see `.gitignore`). Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from Kaggle and place them in a `data/` folder to run the code.

> **`tmdb_5000_credits.csv` is downloaded but not currently used.** All cleaning, features, and modeling in this project rely only on `tmdb_5000_movies.csv`. The credits file (cast and crew data) is a planned future addition — see [Future Improvements](#future-improvements).

## Approach

### 1. Cleaning
Removed movies with missing/zero budget or revenue (4,803 → 3,229 rows). Defined the target: a movie is a **"Hit"** if `revenue > 2 × budget`, else a **"Flop"**. This gave a reasonably balanced split (1,804 hits / 1,425 flops).

### 2. Feature Engineering
- Parsed the nested JSON `genres` column into clean genre lists, then one-hot encoded the top 8 genres
- Extracted release month from the release date
- Counted number of genres per movie
- Final features: `budget`, `runtime`, `popularity`, `release_month`, `num_genres`, plus 8 genre flags

### 3. Model
Random Forest classifier (scikit-learn), 80/20 train/test split.

**Result: 70% accuracy** on held-out test data (vs. ~56% for a naive "always predict Hit" baseline).

| | Precision | Recall | F1 |
|---|---|---|---|
| Flop | 0.67 | 0.65 | 0.66 |
| Hit | 0.73 | 0.74 | 0.73 |

### 4. Explainability (SHAP)
Used `shap.TreeExplainer` to break down individual predictions into per-feature contributions, showing exactly how much each feature pushed a prediction toward "Hit" or "Flop."

### 5. Agent Layer
A local LLM (Llama 3.2 via [Ollama](https://ollama.com), no API key or cost) takes a movie's SHAP values and answers natural-language questions like *"Why did the model predict this outcome?"*

**Example:**
```
Movie: Avatar
Actual: Hit, Predicted: Hit

Q: Why did the model predict this outcome?

A: Based on the SHAP values, the model predicted the outcome "Hit" because
several features pushed the outcome in that direction. The features that
contributed to this prediction are:
- Popularity: +0.258
- Runtime: +0.062
- Release month: +0.032
- Genre: Adventure (+0.031), Drama (+0.018), Thriller (+0.004)
```

## A note on prompt grounding

An early version of the agent's prompt produced fluent but occasionally invented explanations — e.g. claiming a release month was chosen because it would be "well-received by audiences," a claim SHAP values don't actually support. This is a known behavior of LLMs: even when given real, correct data, they can pad explanations with plausible-sounding but ungrounded reasoning.

I fixed this by explicitly constraining the prompt to only use the provided SHAP values and instructing the model to say "I don't know" rather than speculate. The result was a noticeably more accurate, grounded explanation — a small but concrete example of how prompt design affects factual reliability in LLM applications.

## Future Improvements

- **Use `tmdb_5000_credits.csv`**: merge on movie ID to bring in cast and crew data (e.g. cast size, lead actor, director) — likely a stronger predictor of success than genre/budget alone
- Let the agent search the full dataset, not just the 20% test split
- Try a continuous target (predicted revenue) instead of a binary Hit/Flop cutoff
- Build a simple web UI (e.g. Streamlit) instead of a terminal-based agent

## Limitations

- The agent currently only searches movies in the 20% test split (646 movies), since that's where pre-computed SHAP values are available
- The Hit/Flop threshold (`revenue > 2x budget`) is a simplification — real profitability also depends on marketing spend, distribution splits, and other costs not in this dataset
- Features are limited to metadata (genre, budget, popularity, etc.) — cast, crew, and marketing spend, which likely matter a lot, aren't included
- The local LLM (Llama 3.2) can still occasionally add plausible-sounding but unverified reasoning, even with a tightened prompt

## Tech Stack

- Python, pandas, scikit-learn
- SHAP for explainability
- Ollama + Llama 3.2 for the local agent layer (no API cost)

## Running it

```bash
pip3 install pandas scikit-learn shap ollama

# Install Ollama (ollama.com) and pull the model
ollama pull llama3.2

python3 clean.py       # explore the cleaned data
python3 features.py    # explore engineered features
python3 train.py       # train and evaluate the model
python3 explain.py     # see a single SHAP explanation
python3 agent.py        # interactive agent — ask questions about any test-set movie
```
