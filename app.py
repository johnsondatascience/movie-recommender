"""
Movie Recommender System - Interactive ML Demo
===============================================
A Streamlit application demonstrating recommendation systems
using collaborative filtering and content-based embeddings.

Author: Michael Johnson
Purpose: Portfolio piece showcasing streaming/personalization expertise
Background: Built recommendation systems for 100M+ users at Pluto TV
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-top: 0;
    }
    .movie-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .rec-score {
        font-size: 1.5rem;
        font-weight: bold;
    }
    .genre-tag {
        display: inline-block;
        background-color: #e0e0e0;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin: 2px;
    }
    .stRating > div {
        justify-content: center;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# DATA GENERATION - Synthetic MovieLens-like Dataset
# ============================================================================

@st.cache_data
def generate_movie_catalog():
    """
    Generate a synthetic movie catalog mimicking MovieLens structure.
    In production at Pluto TV, this would connect to the content metadata service.
    """
    np.random.seed(42)
    
    # Movie titles with realistic naming
    movies_data = [
        # Action/Adventure
        {"movieId": 1, "title": "The Dark Knight (2008)", "genres": "Action|Crime|Drama", "year": 2008},
        {"movieId": 2, "title": "Inception (2010)", "genres": "Action|Adventure|Sci-Fi", "year": 2010},
        {"movieId": 3, "title": "The Matrix (1999)", "genres": "Action|Sci-Fi", "year": 1999},
        {"movieId": 4, "title": "Mad Max: Fury Road (2015)", "genres": "Action|Adventure|Sci-Fi", "year": 2015},
        {"movieId": 5, "title": "Die Hard (1988)", "genres": "Action|Thriller", "year": 1988},
        {"movieId": 6, "title": "Gladiator (2000)", "genres": "Action|Adventure|Drama", "year": 2000},
        {"movieId": 7, "title": "John Wick (2014)", "genres": "Action|Crime|Thriller", "year": 2014},
        
        # Sci-Fi
        {"movieId": 8, "title": "Interstellar (2014)", "genres": "Adventure|Drama|Sci-Fi", "year": 2014},
        {"movieId": 9, "title": "Blade Runner 2049 (2017)", "genres": "Drama|Mystery|Sci-Fi", "year": 2017},
        {"movieId": 10, "title": "Arrival (2016)", "genres": "Drama|Mystery|Sci-Fi", "year": 2016},
        {"movieId": 11, "title": "Ex Machina (2014)", "genres": "Drama|Mystery|Sci-Fi", "year": 2014},
        {"movieId": 12, "title": "The Martian (2015)", "genres": "Adventure|Drama|Sci-Fi", "year": 2015},
        
        # Drama
        {"movieId": 13, "title": "The Shawshank Redemption (1994)", "genres": "Drama", "year": 1994},
        {"movieId": 14, "title": "Forrest Gump (1994)", "genres": "Comedy|Drama|Romance", "year": 1994},
        {"movieId": 15, "title": "The Godfather (1972)", "genres": "Crime|Drama", "year": 1972},
        {"movieId": 16, "title": "Pulp Fiction (1994)", "genres": "Crime|Drama", "year": 1994},
        {"movieId": 17, "title": "Fight Club (1999)", "genres": "Drama", "year": 1999},
        {"movieId": 18, "title": "Schindler's List (1993)", "genres": "Biography|Drama|History", "year": 1993},
        {"movieId": 19, "title": "The Green Mile (1999)", "genres": "Crime|Drama|Fantasy", "year": 1999},
        
        # Comedy
        {"movieId": 20, "title": "The Grand Budapest Hotel (2014)", "genres": "Adventure|Comedy|Crime", "year": 2014},
        {"movieId": 21, "title": "Superbad (2007)", "genres": "Comedy", "year": 2007},
        {"movieId": 22, "title": "The Big Lebowski (1998)", "genres": "Comedy|Crime", "year": 1998},
        {"movieId": 23, "title": "Groundhog Day (1993)", "genres": "Comedy|Fantasy|Romance", "year": 1993},
        {"movieId": 24, "title": "Anchorman (2004)", "genres": "Comedy", "year": 2004},
        
        # Horror/Thriller
        {"movieId": 25, "title": "Get Out (2017)", "genres": "Horror|Mystery|Thriller", "year": 2017},
        {"movieId": 26, "title": "The Silence of the Lambs (1991)", "genres": "Crime|Drama|Thriller", "year": 1991},
        {"movieId": 27, "title": "A Quiet Place (2018)", "genres": "Drama|Horror|Sci-Fi", "year": 2018},
        {"movieId": 28, "title": "Hereditary (2018)", "genres": "Drama|Horror|Mystery", "year": 2018},
        {"movieId": 29, "title": "The Shining (1980)", "genres": "Drama|Horror", "year": 1980},
        
        # Animation
        {"movieId": 30, "title": "Spider-Man: Into the Spider-Verse (2018)", "genres": "Animation|Action|Adventure", "year": 2018},
        {"movieId": 31, "title": "Toy Story (1995)", "genres": "Animation|Adventure|Comedy", "year": 1995},
        {"movieId": 32, "title": "Up (2009)", "genres": "Animation|Adventure|Comedy", "year": 2009},
        {"movieId": 33, "title": "WALL-E (2008)", "genres": "Animation|Adventure|Family", "year": 2008},
        {"movieId": 34, "title": "Coco (2017)", "genres": "Animation|Adventure|Family", "year": 2017},
        
        # Romance
        {"movieId": 35, "title": "The Notebook (2004)", "genres": "Drama|Romance", "year": 2004},
        {"movieId": 36, "title": "Pride and Prejudice (2005)", "genres": "Drama|Romance", "year": 2005},
        {"movieId": 37, "title": "La La Land (2016)", "genres": "Comedy|Drama|Romance", "year": 2016},
        {"movieId": 38, "title": "Before Sunrise (1995)", "genres": "Drama|Romance", "year": 1995},
        
        # Documentary style/Biographical
        {"movieId": 39, "title": "The Social Network (2010)", "genres": "Biography|Drama", "year": 2010},
        {"movieId": 40, "title": "Whiplash (2014)", "genres": "Drama|Music", "year": 2014},
        
        # More variety
        {"movieId": 41, "title": "Parasite (2019)", "genres": "Comedy|Drama|Thriller", "year": 2019},
        {"movieId": 42, "title": "Joker (2019)", "genres": "Crime|Drama|Thriller", "year": 2019},
        {"movieId": 43, "title": "Dune (2021)", "genres": "Action|Adventure|Drama", "year": 2021},
        {"movieId": 44, "title": "Everything Everywhere All at Once (2022)", "genres": "Action|Adventure|Comedy", "year": 2022},
        {"movieId": 45, "title": "The Lord of the Rings: Fellowship (2001)", "genres": "Action|Adventure|Drama", "year": 2001},
        {"movieId": 46, "title": "Avengers: Endgame (2019)", "genres": "Action|Adventure|Drama", "year": 2019},
        {"movieId": 47, "title": "Black Panther (2018)", "genres": "Action|Adventure|Sci-Fi", "year": 2018},
        {"movieId": 48, "title": "The Prestige (2006)", "genres": "Drama|Mystery|Sci-Fi", "year": 2006},
        {"movieId": 49, "title": "Memento (2000)", "genres": "Mystery|Thriller", "year": 2000},
        {"movieId": 50, "title": "Gone Girl (2014)", "genres": "Drama|Mystery|Thriller", "year": 2014},
    ]
    
    return pd.DataFrame(movies_data)


@st.cache_data
def generate_synthetic_ratings(n_users=500, movies_df=None):
    """
    Generate synthetic user ratings mimicking real viewing patterns.
    
    At Pluto TV, we observed distinct user segments with different preferences.
    This synthetic data models that behavior for demonstration purposes.
    """
    np.random.seed(42)
    
    if movies_df is None:
        movies_df = generate_movie_catalog()
    
    n_movies = len(movies_df)
    movie_ids = movies_df['movieId'].tolist()
    
    # Create user preference archetypes (similar to user segments at Pluto TV)
    archetypes = {
        'action_fan': {'Action': 0.9, 'Sci-Fi': 0.7, 'Adventure': 0.8, 'Drama': 0.4, 'Comedy': 0.3, 'Horror': 0.5, 'Romance': 0.2, 'Animation': 0.4},
        'drama_lover': {'Action': 0.3, 'Sci-Fi': 0.4, 'Adventure': 0.4, 'Drama': 0.9, 'Comedy': 0.5, 'Horror': 0.3, 'Romance': 0.7, 'Animation': 0.3},
        'comedy_buff': {'Action': 0.4, 'Sci-Fi': 0.4, 'Adventure': 0.5, 'Drama': 0.5, 'Comedy': 0.9, 'Horror': 0.2, 'Romance': 0.6, 'Animation': 0.7},
        'horror_enthusiast': {'Action': 0.5, 'Sci-Fi': 0.6, 'Adventure': 0.4, 'Drama': 0.5, 'Comedy': 0.3, 'Horror': 0.9, 'Romance': 0.2, 'Animation': 0.2},
        'scifi_nerd': {'Action': 0.7, 'Sci-Fi': 0.95, 'Adventure': 0.7, 'Drama': 0.5, 'Comedy': 0.4, 'Horror': 0.4, 'Romance': 0.2, 'Animation': 0.5},
        'family_viewer': {'Action': 0.4, 'Sci-Fi': 0.4, 'Adventure': 0.7, 'Drama': 0.4, 'Comedy': 0.8, 'Horror': 0.1, 'Romance': 0.5, 'Animation': 0.95},
        'eclectic': {'Action': 0.6, 'Sci-Fi': 0.6, 'Adventure': 0.6, 'Drama': 0.6, 'Comedy': 0.6, 'Horror': 0.6, 'Romance': 0.6, 'Animation': 0.6},
    }
    
    archetype_names = list(archetypes.keys())
    
    ratings_list = []
    
    for user_id in range(1, n_users + 1):
        # Assign user to an archetype (with some randomness)
        archetype = np.random.choice(archetype_names)
        prefs = archetypes[archetype]
        
        # Each user rates 15-40 movies (similar to Pluto TV engagement patterns)
        n_ratings = np.random.randint(15, 40)
        rated_movies = np.random.choice(movie_ids, n_ratings, replace=False)
        
        for movie_id in rated_movies:
            movie = movies_df[movies_df['movieId'] == movie_id].iloc[0]
            genres = movie['genres'].split('|')
            
            # Calculate base rating from genre preferences
            genre_scores = [prefs.get(g, 0.5) for g in genres]
            base_rating = np.mean(genre_scores) * 5
            
            # Add noise and clamp
            rating = base_rating + np.random.normal(0, 0.8)
            rating = np.clip(rating, 0.5, 5.0)
            rating = round(rating * 2) / 2  # Round to nearest 0.5
            
            ratings_list.append({
                'userId': user_id,
                'movieId': movie_id,
                'rating': rating,
                'archetype': archetype
            })
    
    return pd.DataFrame(ratings_list)


# ============================================================================
# RECOMMENDATION ALGORITHMS
# ============================================================================

@st.cache_resource
def build_collaborative_filter_model(ratings_df, movies_df, n_factors=20):
    """
    Build a collaborative filtering model using matrix factorization (SVD).
    
    This approach is similar to what we used at Pluto TV for the initial
    recommendation layer, though we operated at 100M+ user scale.
    
    Key insight: SVD captures latent factors that represent user preferences
    and movie characteristics that aren't explicitly labeled.
    """
    # Create user-item matrix
    user_ids = ratings_df['userId'].unique()
    movie_ids = movies_df['movieId'].tolist()
    
    user_id_map = {uid: idx for idx, uid in enumerate(user_ids)}
    movie_id_map = {mid: idx for idx, mid in enumerate(movie_ids)}
    
    n_users = len(user_ids)
    n_movies = len(movie_ids)
    
    # Initialize matrix with zeros (unrated = 0)
    R = np.zeros((n_users, n_movies))
    
    # Fill in ratings
    for _, row in ratings_df.iterrows():
        if row['userId'] in user_id_map and row['movieId'] in movie_id_map:
            u_idx = user_id_map[row['userId']]
            m_idx = movie_id_map[row['movieId']]
            R[u_idx, m_idx] = row['rating']
    
    # Mean-center the ratings (only where we have ratings)
    R_masked = np.ma.masked_equal(R, 0)
    user_means = np.ma.mean(R_masked, axis=1).filled(0)
    
    # Subtract user means (for normalization)
    R_centered = R.copy()
    for i in range(n_users):
        R_centered[i, R[i, :] > 0] -= user_means[i]
    
    # Apply SVD
    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    U = svd.fit_transform(R_centered)  # User factors
    Vt = svd.components_  # Item factors
    
    # Reconstruct ratings
    R_pred = np.dot(U, Vt)
    
    # Add back user means
    for i in range(n_users):
        R_pred[i, :] += user_means[i]
    
    return {
        'user_factors': U,
        'item_factors': Vt.T,
        'user_id_map': user_id_map,
        'movie_id_map': movie_id_map,
        'user_means': user_means,
        'R_pred': R_pred,
        'svd': svd
    }


@st.cache_data
def build_content_embeddings(movies_df):
    """
    Build content-based embeddings using genre features.
    
    In production at Pluto TV, we used transformer-based embeddings from
    title, description, and metadata. For this demo, we use genre one-hot
    encoding combined with year normalization.
    
    This approach is similar to the entity resolution project where I used
    sentence-transformers for document similarity.
    """
    # Extract all unique genres
    all_genres = set()
    for genres in movies_df['genres']:
        all_genres.update(genres.split('|'))
    all_genres = sorted(list(all_genres))
    
    # Create genre one-hot encoding
    n_movies = len(movies_df)
    n_genres = len(all_genres)
    
    genre_matrix = np.zeros((n_movies, n_genres))
    
    for idx, row in movies_df.iterrows():
        movie_genres = row['genres'].split('|')
        for genre in movie_genres:
            if genre in all_genres:
                genre_idx = all_genres.index(genre)
                genre_matrix[idx, genre_idx] = 1
    
    # Normalize year as a feature
    years = movies_df['year'].values
    year_normalized = (years - years.min()) / (years.max() - years.min() + 1)
    
    # Combine genre features with year
    embeddings = np.column_stack([genre_matrix, year_normalized])
    
    # Normalize embeddings
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    return embeddings_scaled, all_genres


def get_collaborative_recommendations(user_ratings, cf_model, movies_df, n_recs=10):
    """
    Generate recommendations for a new user using collaborative filtering.
    
    For cold-start users (new users with few ratings), we use a weighted
    combination of similar user predictions. This was a key challenge at
    Pluto TV when onboarding 100M+ users.
    """
    movie_id_map = cf_model['movie_id_map']
    item_factors = cf_model['item_factors']
    user_factors = cf_model['user_factors']
    user_means = cf_model['user_means']
    
    # Create new user's rating vector
    n_movies = len(movie_id_map)
    new_user_vec = np.zeros(n_movies)
    
    for movie_id, rating in user_ratings.items():
        if movie_id in movie_id_map:
            new_user_vec[movie_id_map[movie_id]] = rating
    
    # Find rated movies
    rated_mask = new_user_vec > 0
    
    if rated_mask.sum() == 0:
        return pd.DataFrame()
    
    # Mean-center new user ratings
    new_user_mean = new_user_vec[rated_mask].mean()
    new_user_centered = new_user_vec.copy()
    new_user_centered[rated_mask] -= new_user_mean
    
    # Project new user into latent space using least squares
    # This finds the best latent factors for the new user
    rated_item_factors = item_factors[rated_mask]
    rated_ratings = new_user_centered[rated_mask]
    
    # Solve for new user factors
    new_user_factors = np.linalg.lstsq(rated_item_factors, rated_ratings, rcond=None)[0]
    
    # Predict ratings for all movies
    predictions = np.dot(item_factors, new_user_factors) + new_user_mean
    
    # Filter out already rated movies
    predictions[rated_mask] = -np.inf
    
    # Get top recommendations
    top_indices = np.argsort(predictions)[::-1][:n_recs]
    
    # Reverse lookup movie IDs
    idx_to_movie = {v: k for k, v in movie_id_map.items()}
    
    recommendations = []
    for idx in top_indices:
        if predictions[idx] > -np.inf:
            movie_id = idx_to_movie[idx]
            movie_info = movies_df[movies_df['movieId'] == movie_id].iloc[0]
            recommendations.append({
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'predicted_rating': min(5.0, max(0.5, predictions[idx])),
                'method': 'Collaborative Filtering'
            })
    
    return pd.DataFrame(recommendations)


def get_content_recommendations(user_ratings, movies_df, embeddings, n_recs=10):
    """
    Generate recommendations using content-based filtering.
    
    This builds a user profile from the movies they've rated highly,
    then finds similar unwatched movies. At Pluto TV, this was particularly
    useful for cold-start users and niche content discovery.
    """
    # Build user profile from highly-rated movies
    liked_embeddings = []
    disliked_embeddings = []
    
    for movie_id, rating in user_ratings.items():
        movie_idx = movies_df[movies_df['movieId'] == movie_id].index
        if len(movie_idx) > 0:
            idx = movie_idx[0]
            if rating >= 4.0:
                liked_embeddings.append(embeddings[idx] * (rating / 5.0))
            elif rating <= 2.0:
                disliked_embeddings.append(embeddings[idx])
    
    if len(liked_embeddings) == 0:
        return pd.DataFrame()
    
    # Average liked embeddings to create user profile
    user_profile = np.mean(liked_embeddings, axis=0)
    
    # Optional: subtract disliked profile
    if len(disliked_embeddings) > 0:
        dislike_profile = np.mean(disliked_embeddings, axis=0)
        user_profile = user_profile - 0.3 * dislike_profile
    
    # Calculate similarity to all movies
    similarities = cosine_similarity([user_profile], embeddings)[0]
    
    # Filter out already rated movies
    rated_movie_ids = set(user_ratings.keys())
    
    recommendations = []
    for idx in np.argsort(similarities)[::-1]:
        movie_id = movies_df.iloc[idx]['movieId']
        if movie_id not in rated_movie_ids:
            movie_info = movies_df.iloc[idx]
            recommendations.append({
                'movieId': movie_id,
                'title': movie_info['title'],
                'genres': movie_info['genres'],
                'similarity_score': similarities[idx],
                'method': 'Content-Based'
            })
            
            if len(recommendations) >= n_recs:
                break
    
    return pd.DataFrame(recommendations)


def get_hybrid_recommendations(user_ratings, cf_model, movies_df, embeddings, 
                               n_recs=10, cf_weight=0.6):
    """
    Combine collaborative and content-based recommendations.
    
    At Pluto TV, we found that hybrid approaches consistently outperformed
    single-method recommendations, especially for users with diverse tastes.
    
    The weighting between CF and content-based can be tuned based on:
    - User's rating history length (more ratings = more weight to CF)
    - Content freshness requirements
    - Business rules (e.g., promoting new content)
    """
    # Get both recommendation sets
    cf_recs = get_collaborative_recommendations(user_ratings, cf_model, movies_df, n_recs * 2)
    content_recs = get_content_recommendations(user_ratings, movies_df, embeddings, n_recs * 2)
    
    if cf_recs.empty and content_recs.empty:
        return pd.DataFrame()
    
    # Normalize scores
    if not cf_recs.empty:
        cf_recs['norm_score'] = (cf_recs['predicted_rating'] - 0.5) / 4.5
    if not content_recs.empty:
        content_recs['norm_score'] = content_recs['similarity_score']
    
    # Combine recommendations
    all_movies = set()
    movie_scores = {}
    movie_info = {}
    
    if not cf_recs.empty:
        for _, row in cf_recs.iterrows():
            mid = row['movieId']
            all_movies.add(mid)
            movie_scores[mid] = movie_scores.get(mid, 0) + cf_weight * row['norm_score']
            movie_info[mid] = {'title': row['title'], 'genres': row['genres']}
    
    if not content_recs.empty:
        for _, row in content_recs.iterrows():
            mid = row['movieId']
            all_movies.add(mid)
            movie_scores[mid] = movie_scores.get(mid, 0) + (1 - cf_weight) * row['norm_score']
            movie_info[mid] = {'title': row['title'], 'genres': row['genres']}
    
    # Sort by combined score
    sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)
    
    recommendations = []
    for movie_id, score in sorted_movies[:n_recs]:
        recommendations.append({
            'movieId': movie_id,
            'title': movie_info[movie_id]['title'],
            'genres': movie_info[movie_id]['genres'],
            'hybrid_score': score,
            'method': 'Hybrid'
        })
    
    return pd.DataFrame(recommendations)


# ============================================================================
# VISUALIZATION HELPERS
# ============================================================================

def create_embedding_visualization(movies_df, embeddings, user_ratings=None):
    """
    Create 2D visualization of movie embeddings using PCA.
    
    This helps explain how content-based recommendations work by
    showing movies positioned by their feature similarity.
    """
    from sklearn.decomposition import PCA
    
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(embeddings)
    
    # Determine point colors based on primary genre
    primary_genres = []
    for genres in movies_df['genres']:
        primary_genres.append(genres.split('|')[0])
    
    movies_df_vis = movies_df.copy()
    movies_df_vis['x'] = embeddings_2d[:, 0]
    movies_df_vis['y'] = embeddings_2d[:, 1]
    movies_df_vis['primary_genre'] = primary_genres
    
    # Mark rated movies if provided
    if user_ratings:
        movies_df_vis['rated'] = movies_df_vis['movieId'].isin(user_ratings.keys())
        movies_df_vis['user_rating'] = movies_df_vis['movieId'].map(user_ratings).fillna(0)
    else:
        movies_df_vis['rated'] = False
        movies_df_vis['user_rating'] = 0
    
    fig = px.scatter(
        movies_df_vis,
        x='x', y='y',
        color='primary_genre',
        hover_data=['title', 'genres', 'year'],
        title='Movie Embeddings (2D PCA Projection)',
        labels={'x': 'Component 1', 'y': 'Component 2'}
    )
    
    # Highlight rated movies
    if user_ratings:
        rated_df = movies_df_vis[movies_df_vis['rated']]
        fig.add_trace(go.Scatter(
            x=rated_df['x'],
            y=rated_df['y'],
            mode='markers',
            marker=dict(
                size=15,
                color=rated_df['user_rating'],
                colorscale='RdYlGn',
                line=dict(width=2, color='black'),
                showscale=True,
                colorbar=dict(title='Your Rating')
            ),
            text=rated_df['title'],
            name='Your Rated Movies',
            hovertemplate='%{text}<br>Rating: %{marker.color:.1f}<extra></extra>'
        ))
    
    fig.update_layout(
        height=500,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    
    return fig


def create_genre_distribution_chart(user_ratings, movies_df):
    """Visualize the genre distribution of user's rated movies."""
    
    genre_counts = defaultdict(float)
    genre_ratings = defaultdict(list)
    
    for movie_id, rating in user_ratings.items():
        movie = movies_df[movies_df['movieId'] == movie_id]
        if not movie.empty:
            genres = movie.iloc[0]['genres'].split('|')
            for genre in genres:
                genre_counts[genre] += 1
                genre_ratings[genre].append(rating)
    
    if not genre_counts:
        return None
    
    # Calculate average rating per genre
    df = pd.DataFrame({
        'Genre': list(genre_counts.keys()),
        'Count': list(genre_counts.values()),
        'Avg Rating': [np.mean(genre_ratings[g]) for g in genre_counts.keys()]
    })
    df = df.sort_values('Count', ascending=True)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=df['Genre'],
        x=df['Count'],
        orientation='h',
        marker=dict(
            color=df['Avg Rating'],
            colorscale='RdYlGn',
            cmin=1,
            cmax=5,
            colorbar=dict(title='Avg Rating')
        ),
        text=[f"{r:.1f}★" for r in df['Avg Rating']],
        textposition='outside',
        name='Movies Rated'
    ))
    
    fig.update_layout(
        title='Your Genre Preferences',
        xaxis_title='Number of Movies Rated',
        yaxis_title='Genre',
        height=400,
        showlegend=False
    )
    
    return fig


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    # Header
    st.markdown('<p class="main-header">🎬 Movie Recommender</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Personalized recommendations using collaborative filtering and content embeddings</p>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.markdown("### About This Demo")
        st.markdown("""
        This application demonstrates a production-style recommendation system using:
        
        - **Collaborative Filtering** (Matrix Factorization/SVD)
        - **Content-Based Filtering** (Genre Embeddings)
        - **Hybrid Recommendations** (Weighted Ensemble)
        
        **Dataset:** Synthetic catalog modeling real viewing patterns observed at Pluto TV (100M+ users).
        """)
        
        st.markdown("---")
        st.markdown("### Recommendation Settings")
        
        n_recommendations = st.slider("Number of recommendations", 5, 20, 10)
        
        rec_method = st.selectbox(
            "Algorithm",
            ["Hybrid (Recommended)", "Collaborative Filtering Only", "Content-Based Only"]
        )
        
        if rec_method == "Hybrid (Recommended)":
            cf_weight = st.slider(
                "Collaborative Filter Weight",
                0.0, 1.0, 0.6, 0.1,
                help="Higher = more weight to user behavior patterns"
            )
        else:
            cf_weight = 0.6
        
        st.markdown("---")
        st.markdown("### Created By")
        st.markdown("""
        **Michael Johnson**  
        Senior Data Scientist  
        
        *Background:*
        - Built personalization systems for 100M+ users at Pluto TV
        - Experience with RAG and embedding systems (98% accuracy in entity resolution)
        - MS Statistics, MA Economics
        """)
    
    # Load data
    with st.spinner("Loading movie catalog..."):
        movies_df = generate_movie_catalog()
        ratings_df = generate_synthetic_ratings(movies_df=movies_df)
        cf_model = build_collaborative_filter_model(ratings_df, movies_df)
        embeddings, all_genres = build_content_embeddings(movies_df)
    
    # Initialize session state for user ratings
    if 'user_ratings' not in st.session_state:
        st.session_state.user_ratings = {}
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Rate Movies", 
        "📊 Your Recommendations", 
        "🔬 How It Works",
        "📈 Model Insights"
    ])
    
    # TAB 1: Rate Movies
    with tab1:
        st.markdown("### Rate Some Movies to Get Started")
        st.markdown("Rate at least **5 movies** to get personalized recommendations. The more you rate, the better!")
        
        # Show current rating count
        n_rated = len(st.session_state.user_ratings)
        if n_rated > 0:
            st.success(f"✓ You've rated **{n_rated}** movies. {'Ready for recommendations!' if n_rated >= 5 else f'Rate {5 - n_rated} more for recommendations.'}")
        
        # Quick rating interface
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Genre filter
            genre_filter = st.multiselect(
                "Filter by genre",
                all_genres,
                default=[],
                help="Select genres to filter the movie list"
            )
        
        with col2:
            # Search
            search_term = st.text_input("Search movies", placeholder="Type to search...")
        
        # Filter movies
        filtered_movies = movies_df.copy()
        
        if genre_filter:
            mask = filtered_movies['genres'].apply(
                lambda x: any(g in x.split('|') for g in genre_filter)
            )
            filtered_movies = filtered_movies[mask]
        
        if search_term:
            mask = filtered_movies['title'].str.lower().str.contains(search_term.lower())
            filtered_movies = filtered_movies[mask]
        
        # Display movies in a grid
        st.markdown("---")
        
        # Organize into rows of 3
        movies_per_row = 3
        rows = [filtered_movies.iloc[i:i+movies_per_row] for i in range(0, len(filtered_movies), movies_per_row)]
        
        for row_movies in rows:
            cols = st.columns(movies_per_row)
            for idx, (_, movie) in enumerate(row_movies.iterrows()):
                with cols[idx]:
                    movie_id = movie['movieId']
                    current_rating = st.session_state.user_ratings.get(movie_id, 0)
                    
                    # Movie card
                    st.markdown(f"**{movie['title']}**")
                    st.caption(movie['genres'].replace('|', ' • '))
                    
                    # Rating slider
                    rating = st.slider(
                        "Rate",
                        0.0, 5.0, float(current_rating),
                        0.5,
                        key=f"rating_{movie_id}",
                        label_visibility="collapsed"
                    )
                    
                    if rating > 0:
                        st.session_state.user_ratings[movie_id] = rating
                    elif movie_id in st.session_state.user_ratings:
                        del st.session_state.user_ratings[movie_id]
                    
                    # Visual rating display
                    if rating > 0:
                        stars = "★" * int(rating) + ("½" if rating % 1 else "")
                        st.markdown(f"<span style='color: gold; font-size: 1.2em;'>{stars}</span> ({rating})", unsafe_allow_html=True)
                    else:
                        st.caption("Not rated")
                    
                    st.markdown("---")
        
        # Clear ratings button
        if st.session_state.user_ratings:
            if st.button("🗑️ Clear All Ratings"):
                st.session_state.user_ratings = {}
                st.rerun()
    
    # TAB 2: Recommendations
    with tab2:
        st.markdown("### Your Personalized Recommendations")
        
        user_ratings = st.session_state.user_ratings
        
        if len(user_ratings) < 5:
            st.warning(f"⚠️ Please rate at least 5 movies to get recommendations. You've rated {len(user_ratings)} so far.")
            st.markdown("👈 Go to the **Rate Movies** tab to rate more movies!")
        else:
            # Generate recommendations based on selected method
            with st.spinner("Generating personalized recommendations..."):
                if rec_method == "Collaborative Filtering Only":
                    recommendations = get_collaborative_recommendations(
                        user_ratings, cf_model, movies_df, n_recommendations
                    )
                    score_col = 'predicted_rating'
                    score_label = 'Predicted Rating'
                elif rec_method == "Content-Based Only":
                    recommendations = get_content_recommendations(
                        user_ratings, movies_df, embeddings, n_recommendations
                    )
                    score_col = 'similarity_score'
                    score_label = 'Similarity Score'
                else:
                    recommendations = get_hybrid_recommendations(
                        user_ratings, cf_model, movies_df, embeddings, 
                        n_recommendations, cf_weight
                    )
                    score_col = 'hybrid_score'
                    score_label = 'Hybrid Score'
            
            if recommendations.empty:
                st.error("Could not generate recommendations. Please try rating more movies.")
            else:
                # Summary metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Movies You've Rated", len(user_ratings))
                with col2:
                    avg_rating = np.mean(list(user_ratings.values()))
                    st.metric("Your Average Rating", f"{avg_rating:.1f} ★")
                with col3:
                    st.metric("Recommendations", len(recommendations))
                
                st.markdown("---")
                
                # Display recommendations
                for idx, row in recommendations.iterrows():
                    col1, col2 = st.columns([4, 1])
                    
                    with col1:
                        st.markdown(f"### {idx + 1}. {row['title']}")
                        
                        # Genre tags
                        genres_html = " ".join([
                            f'<span class="genre-tag">{g}</span>' 
                            for g in row['genres'].split('|')
                        ])
                        st.markdown(genres_html, unsafe_allow_html=True)
                        
                        # Why this recommendation
                        if rec_method == "Collaborative Filtering Only":
                            st.caption(f"💡 Users with similar taste rated this highly")
                        elif rec_method == "Content-Based Only":
                            st.caption(f"💡 Similar genres and characteristics to movies you liked")
                        else:
                            st.caption(f"💡 Recommended based on both user patterns and content similarity")
                    
                    with col2:
                        score = row[score_col]
                        if score_col == 'predicted_rating':
                            st.markdown(f"<p class='rec-score'>{score:.1f} ★</p>", unsafe_allow_html=True)
                        else:
                            st.markdown(f"<p class='rec-score'>{score:.0%}</p>", unsafe_allow_html=True)
                        st.caption(score_label)
                    
                    st.markdown("---")
                
                # Genre preference chart
                st.markdown("### Your Taste Profile")
                genre_chart = create_genre_distribution_chart(user_ratings, movies_df)
                if genre_chart:
                    st.plotly_chart(genre_chart, use_container_width=True)
    
    # TAB 3: How It Works
    with tab3:
        st.markdown("### How the Recommendation System Works")
        
        st.markdown("""
        This demo implements three recommendation approaches commonly used in production streaming platforms:
        """)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### 🔄 Collaborative Filtering (SVD)
            
            **Concept:** Find users with similar rating patterns and recommend what they liked.
            
            **How it works:**
            1. Build a user-item rating matrix
            2. Apply Singular Value Decomposition (SVD) to find latent factors
            3. Latent factors capture hidden preferences (e.g., "likes complex plots")
            4. Predict ratings by reconstructing the matrix
            
            **Strengths:**
            - Discovers unexpected recommendations
            - Works well with sufficient rating data
            - Captures nuanced taste patterns
            
            **At Pluto TV:** We used this as the foundation for our recommendation engine, though at 100M+ user scale, we employed distributed matrix factorization.
            """)
        
        with col2:
            st.markdown("""
            #### 📊 Content-Based Filtering
            
            **Concept:** Recommend items similar to what the user has liked before.
            
            **How it works:**
            1. Encode movie features as vectors (embeddings)
            2. Build a user profile from highly-rated items
            3. Find unwatched movies with high cosine similarity
            
            **Strengths:**
            - Works well for new users (cold start)
            - Recommendations are explainable
            - Good for niche content discovery
            
            **At Pluto TV:** We combined this with transformer-based embeddings from titles and descriptions for content understanding.
            """)
        
        st.markdown("""
        ---
        
        #### 🔀 Hybrid Approach
        
        The hybrid method combines both approaches with configurable weights. This is the industry standard because:
        
        - **Collaborative filtering** excels at finding unexpected gems
        - **Content-based** ensures recommendations make sense
        - **Together** they cover each other's weaknesses
        
        The weight slider in the sidebar lets you control this balance. More weight to collaborative filtering
        means more "users like you also enjoyed" recommendations.
        
        ---
        
        #### 📐 Technical Architecture
        
        ```
        User Ratings
             │
             ├──► Collaborative Filtering ──► SVD Latent Factors ──► Predicted Ratings
             │                                                              │
             │                                                              ▼
             │                                                    ┌─────────────────┐
             │                                                    │  Score Fusion   │──► Final Recs
             │                                                    └─────────────────┘
             │                                                              ▲
             └──► Content-Based ──► Genre Embeddings ──► Cosine Similarity │
        ```
        """)
        
        # Embedding visualization
        st.markdown("---")
        st.markdown("### Movie Embedding Space")
        st.markdown("""
        This visualization shows movies positioned by their content features (genres, year).
        Movies that are close together have similar characteristics.
        """)
        
        user_ratings = st.session_state.user_ratings if st.session_state.user_ratings else None
        embedding_fig = create_embedding_visualization(movies_df, embeddings, user_ratings)
        st.plotly_chart(embedding_fig, use_container_width=True)
        
        if user_ratings:
            st.info("🎯 Your rated movies are highlighted with a black border. Notice how they cluster based on your preferences!")
    
    # TAB 4: Model Insights
    with tab4:
        st.markdown("### Model Insights & System Statistics")
        
        # Dataset statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Movies in Catalog", len(movies_df))
        with col2:
            st.metric("Synthetic Users", ratings_df['userId'].nunique())
        with col3:
            st.metric("Total Ratings", len(ratings_df))
        with col4:
            st.metric("Avg Ratings/User", f"{len(ratings_df) / ratings_df['userId'].nunique():.1f}")
        
        st.markdown("---")
        
        # Rating distribution
        st.markdown("#### Rating Distribution (Synthetic Dataset)")
        
        fig_ratings = px.histogram(
            ratings_df, x='rating', nbins=10,
            title='Distribution of Ratings',
            labels={'rating': 'Rating', 'count': 'Frequency'},
            color_discrete_sequence=['#667eea']
        )
        fig_ratings.update_layout(height=300)
        st.plotly_chart(fig_ratings, use_container_width=True)
        
        # User archetype distribution
        st.markdown("#### User Archetype Distribution")
        st.markdown("""
        Our synthetic users are generated with different preference archetypes,
        similar to the user segments we identified at Pluto TV.
        """)
        
        archetype_counts = ratings_df.drop_duplicates('userId')['archetype'].value_counts()
        fig_archetypes = px.pie(
            values=archetype_counts.values,
            names=archetype_counts.index,
            title='User Segments'
        )
        fig_archetypes.update_layout(height=400)
        st.plotly_chart(fig_archetypes, use_container_width=True)
        
        # Latent factors visualization
        st.markdown("---")
        st.markdown("#### SVD Latent Factors")
        st.markdown("""
        The SVD decomposition finds hidden dimensions that explain user preferences
        and movie characteristics. Here's the explained variance by factor:
        """)
        
        explained_var = cf_model['svd'].explained_variance_ratio_
        fig_svd = px.bar(
            x=list(range(1, len(explained_var) + 1)),
            y=explained_var * 100,
            labels={'x': 'Latent Factor', 'y': 'Explained Variance (%)'},
            title='SVD Latent Factors - Explained Variance'
        )
        fig_svd.update_layout(height=300)
        st.plotly_chart(fig_svd, use_container_width=True)
        
        st.info(f"""
        **Key Insight:** The first {np.argmax(np.cumsum(explained_var) > 0.8) + 1} factors 
        capture 80% of the variance in user preferences. This dimensionality reduction 
        is what makes collaborative filtering efficient at scale.
        """)
        
        # Technical details
        st.markdown("---")
        st.markdown("#### Technical Implementation")
        
        with st.expander("Collaborative Filtering Code"):
            st.code("""
# Build user-item matrix
R = np.zeros((n_users, n_movies))
for rating in ratings:
    R[user_id, movie_id] = rating

# Mean-center for normalization
user_means = R.mean(axis=1)
R_centered = R - user_means[:, np.newaxis]

# SVD decomposition
svd = TruncatedSVD(n_components=20)
U = svd.fit_transform(R_centered)  # User factors
Vt = svd.components_                # Item factors

# Predict: R_pred = U @ Vt + user_means
            """, language='python')
        
        with st.expander("Content-Based Embedding"):
            st.code("""
# Create genre one-hot encoding
genre_matrix = np.zeros((n_movies, n_genres))
for movie in movies:
    for genre in movie.genres:
        genre_matrix[movie_id, genre_id] = 1

# Normalize and create embeddings
scaler = StandardScaler()
embeddings = scaler.fit_transform(genre_matrix)

# User profile = average of liked movie embeddings
user_profile = np.mean(liked_embeddings, axis=0)

# Recommend by cosine similarity
similarities = cosine_similarity([user_profile], embeddings)
            """, language='python')
        
        with st.expander("Hybrid Scoring"):
            st.code("""
# Normalize scores from each method
cf_scores_norm = (cf_predictions - 0.5) / 4.5
content_scores_norm = similarity_scores

# Weighted combination
hybrid_score = (
    cf_weight * cf_scores_norm + 
    (1 - cf_weight) * content_scores_norm
)

# Rank by combined score
recommendations = sorted(movies, key=hybrid_score, reverse=True)
            """, language='python')
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>🎬 <strong>Movie Recommender System</strong> | Built with Streamlit, scikit-learn & Plotly</p>
        <p>Demonstrating production ML skills for streaming/personalization roles</p>
        <p>© 2026 Michael Johnson | Senior Data Scientist</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
