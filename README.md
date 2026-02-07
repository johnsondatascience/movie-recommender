# 🎬 Movie Recommender System

A production-style recommendation engine demonstrating collaborative filtering, content-based filtering, and hybrid approaches.

## Author

**Michael Johnson** | Senior Data Scientist
- Background: Built personalization systems for 100M+ users at Pluto TV
- Expertise: RAG/embeddings (98% accuracy in entity resolution), Bayesian inference, production ML

## Overview

This Streamlit application demonstrates the core recommendation techniques used in modern streaming platforms:

1. **Collaborative Filtering (SVD)** - Finds users with similar rating patterns
2. **Content-Based Filtering** - Recommends similar movies based on genre embeddings  
3. **Hybrid Approach** - Combines both methods for optimal results

## Features

- **Interactive Rating Interface** - Rate movies and get personalized recommendations
- **Multiple Algorithms** - Switch between collaborative, content-based, or hybrid methods
- **Explainable AI** - Visual explanations of how recommendations are generated
- **Embedding Visualization** - See movies positioned by their content features
- **Model Insights** - Explore latent factors and system statistics

## Technical Highlights

### Collaborative Filtering
- Matrix factorization using Truncated SVD
- Latent factor model captures hidden user preferences
- Handles cold-start through least-squares projection

### Content-Based Filtering  
- Genre one-hot encoding with year normalization
- Cosine similarity for user-profile to item matching
- Negative preference handling (penalizes disliked genres)

### Hybrid Ensemble
- Weighted score fusion with configurable blending
- Normalized scores across methods for fair comparison
- Adapts to user history length

## Running the App

```bash
# Install dependencies
pip install streamlit pandas numpy scikit-learn plotly

# Run the app
streamlit run movie_recommender_app.py
```

## Project Structure

```
movie_recommender_app.py    # Main Streamlit application
├── Data Generation         # Synthetic MovieLens-like dataset
├── Recommendation Engines  # CF, Content-Based, Hybrid algorithms
├── Visualization           # Embedding plots, genre charts
└── Main App               # 4-tab interactive interface
```

## Algorithm Details

### SVD-Based Collaborative Filtering

```python
# User-item matrix decomposition
R = U @ Σ @ Vᵀ

# Where:
# - U: User latent factors (preferences)
# - Σ: Singular values (importance weights)  
# - Vᵀ: Item latent factors (characteristics)

# Prediction for new user:
new_user_factors = solve(item_factors, user_ratings)
predictions = item_factors @ new_user_factors + user_mean
```

### Content-Based Similarity

```python
# User profile from liked movies
user_profile = mean(embeddings[liked_movies])

# Penalize disliked genres
user_profile -= 0.3 * mean(embeddings[disliked_movies])

# Rank by cosine similarity
similarities = cosine_similarity(user_profile, all_embeddings)
```

## Connection to Production Systems

At **Pluto TV**, I built similar systems at a much larger scale:

| This Demo | Production (Pluto TV) |
|-----------|----------------------|
| 50 movies | 40,000+ titles |
| 500 synthetic users | 100M+ real users |
| In-memory SVD | Distributed matrix factorization |
| Genre embeddings | Transformer-based title/description embeddings |
| Single-node | Ray on Databricks |

## Key Metrics from Production Experience

- 15% improvement in retention ROI through optimized churn targeting
- 50TB+ monthly data processing on shared Databricks workspace
- 5% reduction in forecast MAPE for revenue/engagement predictions

## Skills Demonstrated

- ✅ Recommendation system design
- ✅ Collaborative filtering (matrix factorization)
- ✅ Content-based filtering with embeddings
- ✅ Hybrid ensemble methods
- ✅ Cold-start problem handling
- ✅ Interactive data visualization
- ✅ Production ML architecture thinking

---

© 2026 Michael Johnson | [Portfolio Demo for Streaming/Personalization Roles]
