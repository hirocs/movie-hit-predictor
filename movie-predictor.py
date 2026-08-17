import pandas as pd
import json

movies = pd.read_csv("data/tmdb_5000_movies.csv")

# Look at the shape and structure
print(movies.shape)
print(movies[['title', 'budget', 'revenue']].head(10))

# See how the messy genres column actually looks
print(movies['genres'].iloc[0])