import pandas as pd
import json
import shap
import ollama
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

movies = pd.read_csv("data/tmdb_5000_movies.csv")

# Cleaning + target
movies = movies[(movies['budget'] > 0) & (movies['revenue'] > 0)]
movies['is_hit'] = (movies['revenue'] > 2 * movies['budget']).astype(int)

def parse_genres(genre_str):
    return [g['name'] for g in json.loads(genre_str)]

movies['genre_list'] = movies['genres'].apply(parse_genres)
movies['release_date'] = pd.to_datetime(movies['release_date'])
movies['release_month'] = movies['release_date'].dt.month
movies['num_genres'] = movies['genre_list'].apply(len)

top_genres = ['Action', 'Comedy', 'Drama', 'Adventure', 'Thriller', 'Horror', 'Romance', 'Science Fiction']
for genre in top_genres:
    movies[f'genre_{genre}'] = movies['genre_list'].apply(lambda glist: 1 if genre in glist else 0)

feature_cols = ['budget', 'runtime', 'popularity', 'release_month', 'num_genres'] + [f'genre_{g}' for g in top_genres]
movies = movies.dropna(subset=feature_cols)

X = movies[feature_cols]
y = movies['is_hit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# --- AGENT LAYER STARTS HERE ---

def explain_movie(movie_index):
    """Get a movie's prediction + SHAP values, formatted for the LLM"""
    movie_title = movies.loc[X_test.index[movie_index], 'title']
    actual = y_test.iloc[movie_index]
    predicted = model.predict(X_test.iloc[[movie_index]])[0]

    values_for_hit = shap_values[1][movie_index] if isinstance(shap_values, list) else shap_values[movie_index, :, 1]
    contributions = sorted(zip(feature_cols, values_for_hit), key=lambda x: abs(x[1]), reverse=True)

    contribution_text = "\n".join(
        [f"- {feat}: {val:+.3f} ({'pushed toward Hit' if val > 0 else 'pushed toward Flop'})" for feat, val in contributions]
    )

    return movie_title, actual, predicted, contribution_text

def ask_agent(movie_index, question):
    """Send the movie's SHAP explanation + a question to the local LLM"""
    title, actual, predicted, contributions = explain_movie(movie_index)

    prompt = f"""You are explaining a machine learning model's prediction to a user.

Movie: {title}
Actual outcome: {'Hit' if actual == 1 else 'Flop'}
Model's prediction: {'Hit' if predicted == 1 else 'Flop'}

Feature contributions (SHAP values) toward predicting "Hit":
{contributions}

User's question: {question}

Answer the user's question clearly and conversationally, grounding your explanation in the SHAP values above. Don't make up information not present in the data."""

    response = ollama.chat(model='llama3.2', messages=[
        {'role': 'user', 'content': prompt}
    ])
    return response['message']['content']

# --- TRY IT OUT ---

movie_index = 0
answer = ask_agent(movie_index, "Why did the model predict this outcome?")
print(answer)