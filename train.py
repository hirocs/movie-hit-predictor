import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

movies = pd.read_csv("data/tmdb_5000_movies.csv")

# Cleaning + target (same as before)
movies = movies[(movies['budget'] > 0) & (movies['revenue'] > 0)]
movies['is_hit'] = (movies['revenue'] > 2 * movies['budget']).astype(int)

def parse_genres(genre_str):
    genre_list = json.loads(genre_str)
    return [g['name'] for g in genre_list]

movies['genre_list'] = movies['genres'].apply(parse_genres)

# Features (same as before)
movies['release_date'] = pd.to_datetime(movies['release_date'])
movies['release_month'] = movies['release_date'].dt.month
movies['num_genres'] = movies['genre_list'].apply(len)

top_genres = ['Action', 'Comedy', 'Drama', 'Adventure', 'Thriller', 'Horror', 'Romance', 'Science Fiction']
for genre in top_genres:
    movies[f'genre_{genre}'] = movies['genre_list'].apply(lambda glist: 1 if genre in glist else 0)

feature_cols = ['budget', 'runtime', 'popularity', 'release_month', 'num_genres'] + [f'genre_{g}' for g in top_genres]

# Drop any row where a feature is still missing (runtime has a few NaNs sometimes)
movies = movies.dropna(subset=feature_cols)

X = movies[feature_cols]
y = movies['is_hit']

# Split: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# Train a Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))