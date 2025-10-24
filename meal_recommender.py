#meal_recommender.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

class MealRecommender:
    """
    Handles meal data preprocessing, vectorization, and content-based similarity calculation.
    Trained components are saved to a pickle file for use in the hybrid module.
    """
    def __init__(self, data_path='dataset (1).csv', model_output_path='meal_engine_data.pkl'):
        # Ensure the correct file name is used based on your upload
        self.data_path = data_path
        self.model_output_path = model_output_path
        self.df = None
        self.cosine_sim = None
        self.indices = None

    def _create_tags(self, x):
        """Combines relevant features into a single string (the 'soup')."""
        return str(x['catagory']).lower() + ' ' + str(x['description']).lower() + ' ' + \
               str(x['Nutrient']).lower() + ' ' + str(x['Disease']).lower() + ' ' + \
               str(x['Diet']).lower()
    
    def _prepare_data(self):
        """Loads and cleans data, creating the 'tags' column."""
        self.df = pd.read_csv(self.data_path)
        features = ['catagory', 'description', 'Nutrient', 'Disease', 'Diet']
        
        # Fill NaN values with an empty string
        for feature in features:
            self.df[feature] = self.df[feature].fillna('')
            
        self.df['tags'] = self.df.apply(self._create_tags, axis=1)
        
        # Create a series mapping unique meal names to their index
        self.indices = pd.Series(self.df.index, index=self.df['Name'])
        self.indices = self.indices[~self.indices.index.duplicated(keep='first')]

    def train(self):
        """Calculates the TF-IDF matrix and the Cosine Similarity matrix, then saves them."""
        self._prepare_data()
        print(f"Training Meal Recommender on {self.data_path}...")
        
        # 1. TF-IDF Vectorization
        tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_matrix = tfidf.fit_transform(self.df['tags'])
        
        # 2. Cosine Similarity Calculation
        self.cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        print("Training complete. Similarity Matrix created.")
        
        # 3. Save components for use in other modules
        with open(self.model_output_path, 'wb') as f:
            pickle.dump({
                'df': self.df, 
                'cosine_sim': self.cosine_sim,
                'indices': self.indices
            }, f)
        print(f"Trained model components saved to {self.model_output_path}")

    def get_content_recommendations(self, meal_name, top_n=10):
        """Generates the base content-based recommendation list (DataFrame)."""
        if self.cosine_sim is None:
            # Load components if not trained in the current session
            if os.path.exists(self.model_output_path):
                print(f"Loading trained components from {self.model_output_path}...")
                with open(self.model_output_path, 'rb') as f:
                    data = pickle.load(f)
                    self.df = data['df']
                    self.cosine_sim = data['cosine_sim']
                    self.indices = data['indices']
            else:
                return f"Model not trained. Run train() first."

        try:
            idx = self.indices[meal_name]
        except KeyError:
            return f"Error: Meal '{meal_name}' not found in the dataset."

        # Get the pairwise similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))

        # Sort and exclude the meal itself
        # Note: We keep the similarity score for later use in the hybrid model
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1] 

        meal_indices = [i[0] for i in sim_scores]
        
        # Return a DataFrame with meal details and similarity scores
        rec_df = self.df.iloc[meal_indices].copy()
        rec_df['Sim_Score'] = [score[1] for score in sim_scores]
        return rec_df

if __name__ == '__main__':
    # When run directly, train the model and test a simple recommendation
    recommender = MealRecommender()
    recommender.train()
    
    test_meal = 'summer squash salad'
    recommendations = recommender.get_content_recommendations(test_meal, top_n=5)
    
    print(f"\n--- Testing Content-Based Recommender ---")
    print(f"Top 5 Recommendations for '{test_meal}':")
    print(recommendations[['Name', 'catagory', 'Diet', 'Sim_Score']])