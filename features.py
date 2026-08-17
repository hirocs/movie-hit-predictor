import pandas as pd
import json

movies = pd.read_csv("data/tmdb_5000_movies.csv")

# Same cleaning as before
movies = movies[(movies['budget'] > 0) & (movies['revenue'] > 0)]
movies['is_hit'] = (movies['revenue'] > 2 * movies['budget']).astype(int)

def parse_genres(genre_str):
    genre_list = json.loads(genre_str)
    return [g['name'] for g in genre_list]

movies['genre_list'] = movies['genres'].apply(parse_genres)

# --- FEATURE ENGINEERING STARTS HERE ---

# 1. Release month (movies released in summer/holidays often do better)
movies['release_date'] = pd.to_datetime(movies['release_date'])
movies['release_month'] = movies['release_date'].dt.month

# 2. Number of genres a movie has
movies['num_genres'] = movies['genre_list'].apply(len)

# 3. One-hot encode the top genres (turn "is this Action?" into its own 0/1 column)
top_genres = ['Action', 'Comedy', 'Drama', 'Adventure', 'Thriller', 'Horror', 'Romance', 'Science Fiction']
for genre in top_genres:
    movies[f'genre_{genre}'] = movies['genre_list'].apply(lambda glist: 1 if genre in glist else 0)

# Check what we've built
feature_cols = ['budget', 'runtime', 'popularity', 'release_month', 'num_genres'] + [f'genre_{g}' for g in top_genres]
print(movies[feature_cols].head())
print()
print("Any missing values?")
print(movies[feature_cols].isnull().sum())