import pandas as pd
import json

movies = pd.read_csv("data/tmdb_5000_movies.csv")

# Drop rows with missing/zero budget or revenue — these are bad data, not real zeros
movies = movies[(movies['budget'] > 0) & (movies['revenue'] > 0)]
print(f"Rows after removing missing budget/revenue: {len(movies)}")

# Define our target: Hit = revenue > 2x budget
movies['is_hit'] = (movies['revenue'] > 2 * movies['budget']).astype(int)
print(movies['is_hit'].value_counts())

# Parse the messy genres column into a simple list of genre names
def parse_genres(genre_str):
    genre_list = json.loads(genre_str)
    return [g['name'] for g in genre_list]

movies['genre_list'] = movies['genres'].apply(parse_genres)
print(movies[['title', 'genre_list', 'is_hit']].head(10))