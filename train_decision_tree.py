# train_decision_tree.py

import pandas as pd
import pickle
import os
import itertools
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# --- NEW IMPORTS ---
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# --------------------

from user_profile import get_profile_from_metrics 

MEAL_DATA_PATH = 'meal_engine_data.pkl'
MODEL_OUTPUT_PATH = 'decision_tree_model.pkl'

# --- Logic copied from app.py to generate "expert" labels (Unchanged) ---
def _calculate_user_diet_match_score(meal_diet_string, required_diets):
    meal_diets = set(meal_diet_string.lower().split())
    match_count = len(meal_diets.intersection(set(required_diets)))
    return min(0.3, match_count * 0.1) 

def get_rule_based_score(meal, user_profile, explicit_prefs):
    required_diets = user_profile['required_diets']
    health_match_score = _calculate_user_diet_match_score(meal['Diet'], required_diets) * 0.4
    category_pref = explicit_prefs.get('category_pref', '').lower()
    nutrient_pref = explicit_prefs.get('nutrient_pref', '').lower()
    veg_non_pref = explicit_prefs.get('veg_non_pref', '').lower()
    category_match_score = (meal['catagory'].lower() == category_pref) * 0.2
    nutrient_match_score = (meal['Nutrient'].lower() == nutrient_pref) * 0.2
    veg_non_match_score = (meal['Veg_Non'].lower() == veg_non_pref) * 0.2
    final_score = health_match_score + category_match_score + nutrient_match_score + veg_non_match_score
    return final_score
# --- End of copied logic ---


def create_training_data():
    # ... (This function is unchanged from your last correct version)
    print("Loading meal data...")
    if not os.path.exists(MEAL_DATA_PATH):
         print(f"Error: {MEAL_DATA_PATH} not found. Run meal_recommender.py first.")
         return None
    
    with open(MEAL_DATA_PATH, 'rb') as f:
        data = pickle.load(f)
        df_meals = data['df']

    print("Generating synthetic user profiles and preferences...")
    
    profile_inputs = [
        (90, 70, 80, 29), # Overweight -> Weight Loss
        (50, 60, 70, 18), # Underweight -> Weight Gain
        (70, 70, 65, 22)  # Healthy -> Maintenance
    ]
    
    base_profiles = []
    for inputs in profile_inputs:
        profile = get_profile_from_metrics(inputs[0], inputs[1], inputs[2], inputs[3])
        base_profiles.append(profile)

    all_categories = df_meals['catagory'].unique().tolist()
    all_nutrients = df_meals['Nutrient'].unique().tolist()
    all_veg_non = ['veg', 'non-veg']
    
    preference_combos = list(itertools.product(all_categories, all_nutrients, all_veg_non))
    
    training_data = []
    
    print(f"Creating training set by crossing {len(df_meals)} meals with {len(base_profiles) * len(preference_combos)} user scenarios...")

    for base_profile in base_profiles:
        required_diets = set(base_profile['required_diets'])
        
        for (cat_pref, nut_pref, veg_pref) in preference_combos:
            
            explicit_prefs = {
                'category_pref': cat_pref,
                'nutrient_pref': nut_pref,
                'veg_non_pref': veg_pref
            }
            
            for _, meal in df_meals.iterrows():
                
                meal_diets = set(meal['Diet'].lower().split())
                features = {
                    'meal_catagory': meal['catagory'].lower(),
                    'meal_nutrient': meal['Nutrient'].lower(),
                    'meal_veg_non': meal['Veg_Non'].lower(),
                    'pref_catagory': cat_pref.lower(),
                    'pref_nutrient': nut_pref.lower(),
                    'pref_veg_non': veg_pref.lower(),
                    'user_goal': base_profile['goal'],
                    'diet_match_count': len(meal_diets.intersection(required_diets))
                }
                
                rule_score = get_rule_based_score(meal, base_profile, explicit_prefs)
                target = 1 if rule_score > 0.3 else 0 
                
                features['recommend'] = target
                training_data.append(features)

    return pd.DataFrame(training_data)


def train_model():
    df_train = create_training_data()
    
    if df_train is None:
        return

    print(f"Generated {len(df_train)} training samples.")
    
    relevant_samples = df_train[
        (df_train['meal_catagory'] == df_train['pref_catagory']) |
        (df_train['meal_nutrient'] == df_train['pref_nutrient']) |
        (df_train['meal_veg_non'] == df_train['pref_veg_non']) |
        (df_train['diet_match_count'] > 0)
    ]
    print(f"Filtered to {len(relevant_samples)} relevant samples.")
    print("Dataset balance:")
    print(relevant_samples['recommend'].value_counts(normalize=True))
    
    categorical_features = [
        'meal_catagory', 'meal_nutrient', 'meal_veg_non',
        'pref_catagory', 'pref_nutrient', 'pref_veg_non', 
        'user_goal'
    ]
    numeric_features = ['diet_match_count']
    feature_cols = categorical_features + numeric_features
    target_col = 'recommend'
    
    X = relevant_samples[feature_cols]
    y = relevant_samples[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='drop'
    )
    
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', DecisionTreeClassifier(random_state=42, max_depth=15, min_samples_leaf=20))
    ])
    
    print("Training Decision Tree model on raw features...")
    model_pipeline.fit(X_train, y_train)
    print("Training complete.")
    
    # --- NEW EVALUATION & SAVING SECTION ---
    print("\n--- Model Evaluation (on test set) ---")
    y_pred = model_pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    report_str = classification_report(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    print(report_str)
    
    df_report = pd.DataFrame(report_dict).transpose()

    # --- Generate and Save Confusion Matrix ---
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred, labels=model_pipeline.classes_)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Don't Recommend (0)", "Recommend (1)"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix (Test Set)")
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path)
    print(f"Confusion Matrix saved to {cm_path}")

    # --- Get and Save Feature Importances ---
    print("Extracting Feature Importances...")
    try:
        # Get the OneHotEncoder feature names
        ohe_feature_names = model_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features)
        
        # Combine with numeric features
        final_feature_names = numeric_features + list(ohe_feature_names)
        
        # Get importances from the classifier
        importances = model_pipeline.named_steps['classifier'].feature_importances_
        
        df_importances = pd.DataFrame({
            'feature': final_feature_names,
            'importance': importances
        }).sort_values(by='importance', ascending=False)
        
        # We only care about the *top* features
        df_top_importances = df_importances.head(20)
    
    except Exception as e:
        print(f"Could not get feature importances: {e}")
        df_top_importances = pd.DataFrame() # Create empty df

    # --- Save All Metrics to a new file ---
    print("Saving metrics to model_metrics.pkl...")
    metrics_to_save = {
        'classification_report': df_report,
        'confusion_matrix_path': cm_path,
        'feature_importances': df_top_importances
    }
    with open('model_metrics.pkl', 'wb') as f:
        pickle.dump(metrics_to_save, f)
    print("Model metrics saved.")

    # Save the trained model pipeline
    with open(MODEL_OUTPUT_PATH, 'wb') as f:
        pickle.dump(model_pipeline, f)
    print(f"Model pipeline saved to {MODEL_OUTPUT_PATH}")

if __name__ == "__main__":
    train_model()