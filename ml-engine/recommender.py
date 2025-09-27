import pandas as pd
import numpy as np
import sys
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Load CSV files
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(os.path.dirname(script_dir), 'data')

retailers = pd.read_csv(os.path.join(data_dir, 'retailers.csv'))
products = pd.read_csv(os.path.join(data_dir, 'products.csv'))
transactions = pd.read_csv(os.path.join(data_dir, 'transactions.csv'))

# Load feedback data if exists
feedback_data = []
feedback_file = os.path.join(data_dir, 'feedback.json')
if os.path.exists(feedback_file):
    try:
        with open(feedback_file, 'r') as f:
            feedback_data = json.load(f)
    except:
        feedback_data = []

# Merge transactions with product details
merged = transactions.merge(products, on='product_id')

def collaborative_filtering_recommendations(retailer_id, n_recommendations=5):
    """Collaborative filtering based on similar retailers"""
    try:
        # Create user-item matrix
        user_item_matrix = merged.pivot_table(
            index='retailer_id', 
            columns='product_id', 
            values='purchase_date', 
            aggfunc='count', 
            fill_value=0
        )
        
        if retailer_id not in user_item_matrix.index:
            return []
        
        # Calculate similarity between retailers
        user_similarities = cosine_similarity(user_item_matrix)
        user_similarities_df = pd.DataFrame(
            user_similarities, 
            index=user_item_matrix.index, 
            columns=user_item_matrix.index
        )
        
        # Get similar retailers
        similar_retailers = user_similarities_df[retailer_id].sort_values(ascending=False)[1:4]
        
        # Get products bought by similar retailers but not by current retailer
        current_products = set(merged[merged['retailer_id'] == retailer_id]['product_id'])
        recommendations = []
        
        for similar_retailer, similarity in similar_retailers.items():
            similar_products = merged[merged['retailer_id'] == similar_retailer]['product_id']
            new_products = set(similar_products) - current_products
            recommendations.extend(list(new_products))
        
        # Get top recommendations
        product_counts = pd.Series(recommendations).value_counts()
        top_products = product_counts.head(n_recommendations).index.tolist()
        
        return top_products
    except Exception as e:
        print(f"Collaborative filtering error: {e}", file=sys.stderr)
        return []

def content_based_recommendations(retailer_id, n_recommendations=5):
    """Content-based recommendations using product categories"""
    try:
        # Get retailer's purchase history
        retailer_products = merged[merged['retailer_id'] == retailer_id]
        
        if retailer_products.empty:
            # If no history, recommend popular products
            popular_products = merged['product_id'].value_counts().head(n_recommendations).index.tolist()
            return popular_products
        
        # Get categories the retailer has bought from
        bought_categories = retailer_products['category'].unique()
        
        # Find products in similar categories
        similar_products = products[products['category'].isin(bought_categories)]
        
        # Exclude already bought products
        bought_products = set(retailer_products['product_id'])
        similar_products = similar_products[~similar_products['product_id'].isin(bought_products)]
        
        # Sort by price (assuming lower price is better for B2B)
        similar_products = similar_products.sort_values('price')
        
        return similar_products['product_id'].head(n_recommendations).tolist()
    except Exception as e:
        print(f"Content-based filtering error: {e}", file=sys.stderr)
        return []

def trending_recommendations(n_recommendations=3):
    """Get trending products based on recent purchases"""
    try:
        # Convert purchase_date to datetime
        merged['purchase_date'] = pd.to_datetime(merged['purchase_date'])
        
        # Get recent purchases (last 30 days)
        recent_date = merged['purchase_date'].max() - pd.Timedelta(days=30)
        recent_purchases = merged[merged['purchase_date'] >= recent_date]
        
        # Get trending products
        trending = recent_purchases['product_id'].value_counts().head(n_recommendations)
        return trending.index.tolist()
    except Exception as e:
        print(f"Trending recommendations error: {e}", file=sys.stderr)
        return []

def apply_feedback_weights(recommendations, retailer_id):
    """Apply feedback weights to recommendations"""
    try:
        if not feedback_data:
            return recommendations
        
        # Get feedback for this retailer
        retailer_feedback = [f for f in feedback_data if f['retailer_id'] == retailer_id]
        
        if not retailer_feedback:
            return recommendations
        
        # Create feedback weights
        feedback_weights = {}
        for feedback in retailer_feedback:
            product_id = feedback['product_id']
            weight = 1.2 if feedback['liked'] else 0.5
            feedback_weights[product_id] = feedback_weights.get(product_id, 1.0) * weight
        
        # Apply weights and reorder
        weighted_recommendations = []
        for product_id in recommendations:
            weight = feedback_weights.get(product_id, 1.0)
            weighted_recommendations.append((product_id, weight))
        
        # Sort by weight and return product IDs
        weighted_recommendations.sort(key=lambda x: x[1], reverse=True)
        return [pid for pid, _ in weighted_recommendations]
    except Exception as e:
        print(f"Feedback weighting error: {e}", file=sys.stderr)
        return recommendations

def matrix_factorization_recommendations(retailer_id, n_recommendations=5):
    """Matrix Factorization using SVD for recommendations"""
    try:
        # Create user-item matrix
        user_item_matrix = merged.pivot_table(
            index='retailer_id', 
            columns='product_id', 
            values='purchase_date', 
            aggfunc='count', 
            fill_value=0
        )
        
        if retailer_id not in user_item_matrix.index:
            return []
        
        # Apply SVD for dimensionality reduction
        svd = TruncatedSVD(n_components=min(10, user_item_matrix.shape[1]-1))
        user_factors = svd.fit_transform(user_item_matrix)
        item_factors = svd.components_
        
        # Get user index
        user_idx = user_item_matrix.index.get_loc(retailer_id)
        
        # Calculate predicted ratings
        predicted_ratings = np.dot(user_factors[user_idx], item_factors)
        
        # Get products not yet purchased by this retailer
        current_products = set(merged[merged['retailer_id'] == retailer_id]['product_id'])
        available_products = [pid for pid in user_item_matrix.columns if pid not in current_products]
        
        if not available_products:
            return []
        
        # Get ratings for available products
        available_indices = [user_item_matrix.columns.get_loc(pid) for pid in available_products]
        available_ratings = predicted_ratings[available_indices]
        
        # Sort by predicted rating
        sorted_indices = np.argsort(available_ratings)[::-1]
        top_products = [available_products[i] for i in sorted_indices[:n_recommendations]]
        
        return top_products
    except Exception as e:
        print(f"Matrix factorization error: {e}", file=sys.stderr)
        return []

def hybrid_recommendations(retailer_id, n_recommendations=5):
    """Hybrid approach combining multiple recommendation methods"""
    try:
        # Get recommendations from different methods
        collab_recs = collaborative_filtering_recommendations(retailer_id, 2)
        content_recs = content_based_recommendations(retailer_id, 2)
        trending_recs = trending_recommendations(2)
        mf_recs = matrix_factorization_recommendations(retailer_id, 2)
        
        # Weight different methods
        all_recommendations = []
        all_recommendations.extend([(rec, 0.3) for rec in collab_recs])  # Collaborative filtering weight
        all_recommendations.extend([(rec, 0.25) for rec in content_recs])  # Content-based weight
        all_recommendations.extend([(rec, 0.2) for rec in trending_recs])  # Trending weight
        all_recommendations.extend([(rec, 0.25) for rec in mf_recs])  # Matrix factorization weight
        
        # Aggregate scores for each product
        product_scores = defaultdict(float)
        for product_id, weight in all_recommendations:
            product_scores[product_id] += weight
        
        # Sort by score and get top recommendations
        sorted_products = sorted(product_scores.items(), key=lambda x: x[1], reverse=True)
        top_products = [pid for pid, score in sorted_products[:n_recommendations]]
        
        return top_products
    except Exception as e:
        print(f"Hybrid recommendations error: {e}", file=sys.stderr)
        return []

def recommend_products(retailer_id):
    """Main recommendation function combining multiple approaches"""
    try:
        retailer_id = int(retailer_id)
        
        # Use hybrid approach for better recommendations
        hybrid_recs = hybrid_recommendations(retailer_id, 5)
        
        # If hybrid approach doesn't return enough, supplement with other methods
        if len(hybrid_recs) < 5:
            collab_recs = collaborative_filtering_recommendations(retailer_id, 3)
            content_recs = content_based_recommendations(retailer_id, 3)
            trending_recs = trending_recommendations(2)
            
            # Combine and deduplicate
            all_recommendations = hybrid_recs + collab_recs + content_recs + trending_recs
            unique_recommendations = list(dict.fromkeys(all_recommendations))
        else:
            unique_recommendations = hybrid_recs
        
        # Apply feedback weights
        weighted_recommendations = apply_feedback_weights(unique_recommendations, retailer_id)
        
        # Limit to 5 recommendations
        final_recommendations = weighted_recommendations[:5]
        
        # Get product details
        if final_recommendations:
            recommended_products = products[products['product_id'].isin(final_recommendations)]
            # Reorder to match recommendation order
            recommended_products = recommended_products.set_index('product_id').reindex(final_recommendations).reset_index()
            return recommended_products[['product_id', 'name', 'category', 'price']]
        else:
            # Fallback: return popular products
            popular_products = merged['product_id'].value_counts().head(3)
            fallback_products = products[products['product_id'].isin(popular_products.index)]
            return fallback_products[['product_id', 'name', 'category', 'price']]
            
    except Exception as e:
        print(f"Recommendation error: {e}", file=sys.stderr)
        # Return empty DataFrame with proper structure
        return pd.DataFrame(columns=['product_id', 'name', 'category', 'price'])

if __name__ == "__main__":
    retailer_id = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    try:
        recommendations = recommend_products(retailer_id)
        print(recommendations.to_json(orient="records"))
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        print("[]")
