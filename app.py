# app.py

import streamlit as st
import pandas as pd
import pickle
import os
import io
# --- NEW IMPORTS ---
from dotenv import load_dotenv
from groq import Groq, APIError 
# -------------------

from user_profile import get_profile_from_metrics 

# --- LOAD ENVIRONMENT VARIABLES & INITIALIZE GROQ ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if GROQ_API_KEY:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
        LLM_MODEL = "llama-3.1-8b-instant" # A fast and capable model on Groq
        LLM_ACTIVE = True
    except Exception:
        LLM_ACTIVE = False
        st.warning("Groq API key loaded but client initialization failed. LLM features disabled.")
else:
    LLM_ACTIVE = False
    st.warning("GROQ_API_KEY not found in .env file. LLM features are disabled.")


# --- SET STREAMLIT PAGE CONFIG (MUST BE FIRST STREAMLIT COMMAND) ---
st.set_page_config(layout="wide", page_title="Intelligent Meal Recommender")

# --- CUSTOM CSS (Cleaned up) ---
def add_custom_css(image_url):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("{image_url}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown p, .stMarkdown label, .stMarkdown .stMetric, .stMarkdown .stSelectbox, .stMarkdown .stRadio, .stMarkdown .stSlider, .stTextArea label, .stTextArea textarea {{
            color: #f0f2f6; 
            text-shadow: 1px 1px 2px rgba(0,0,0,0.8);
        }}
        .stMarkdown h1 {{ font-size: 3.5em; color: #4CAF50; }} 
        .stMarkdown h2 {{ color: #8BC34A; }} 
        .stMarkdown h3 {{ color: #CDDC39; }} 
        
        /* Main container for tabs, etc. */
        .main .block-container {{
            background: rgba(0, 0, 0, 0.75); 
            padding: 2rem;
            border-radius: 15px;
        }}
        /* Sidebar container */
        .stSidebar .st-emotion-cache-1v0in1u {{
            background: rgba(0, 0, 0, 0.85); /* Darker sidebar */
        }}
        
        .stDataFrame {{
            color: #333; 
        }}
        .stButton button {{
            background-color: #4CAF50;
            color: white;
            border-radius: 5px;
            padding: 10px 20px;
            font-size: 1.2em;
        }}
        .stButton button:hover {{
            background-color: #8BC34A;
        }}
        .stExpander {{
            background: rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            border: none;
            margin-bottom: 1rem;
        }}
        .stExpander header {{
            color: #8BC34A;
        }}
        .stExpander header:hover {{
            color: #CDDC39;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

DEFAULT_BACKGROUND_URL = "https://img.freepik.com/premium-photo/ingredients-cooking-food-background-top-view-black-background_937503-573.jpg"
add_custom_css(DEFAULT_BACKGROUND_URL)


# --- 1. Load Data, ML Model, Cosine Sim, and METRICS (Unchanged) ---
MEAL_DATA_PATH = 'meal_engine_data.pkl'
ML_MODEL_PATH = 'decision_tree_model.pkl'
METRICS_PATH = 'model_metrics.pkl' 

@st.cache_resource
def load_data_and_model():
    if not os.path.exists(MEAL_DATA_PATH):
         st.error(f"Error: Trained meal data not found at {MEAL_DATA_PATH}. Please run meal_recommender.py first.")
         return None, None, None, None, None, None, None
    if not os.path.exists(ML_MODEL_PATH):
        st.error(f"Error: ML Model not found at {ML_MODEL_PATH}. Please run train_decision_tree.py first.")
        return None, None, None, None, None, None, None
    if not os.path.exists(METRICS_PATH):
        st.error(f"Error: Model metrics not found at {METRICS_PATH}. Please run train_decision_tree.py first.")
        return None, None, None, None, None, None, None
    try:
        with open(MEAL_DATA_PATH, 'rb') as f:
            data = pickle.load(f)
            df = data['df']
            categories = sorted(df['catagory'].unique().tolist())
            nutrients = sorted(df['Nutrient'].unique().tolist())
            cosine_sim = data['cosine_sim']
            indices = data['indices']
        with open(ML_MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(METRICS_PATH, 'rb') as f:
            metrics = pickle.load(f)
        return df, categories, nutrients, model, cosine_sim, indices, metrics
    except Exception as e:
        st.error(f"Error loading data or model: {e}")
        return None, None, None, None, None, None, None

(df_meals, meal_categories, meal_nutrients, 
 ml_model, cosine_sim, indices, metrics) = load_data_and_model() 

if df_meals is None or ml_model is None or cosine_sim is None or metrics is None: 
    st.stop()


# --- Initialize Session State (Unchanged) ---
if 'recommendations_generated' not in st.session_state:
    st.session_state.recommendations_generated = False
    st.session_state.recommendations_df = pd.DataFrame()
    st.session_state.final_user_profile = None
if 'messages' not in st.session_state:
    st.session_state.messages = []


# --- 2. Groq LLM Functions (Unchanged) ---

# Function for the one-time summary
def generate_llm_summary(recommendations_df, user_profile, explicit_prefs, custom_prompt):
    recs_data = recommendations_df[['Name', 'Diet', 'description', 'ML_Score']].copy()
    system_prompt = f"""
    You are a professional, motivating nutritionist...
    --- CONTEXT DATA ---
    User Profile:
    - Goal: {user_profile['goal']} (BMI: {user_profile['bmi_category']})
    - Prioritized Diets: {', '.join(user_profile['required_diets'])}
    - Explicit Preferences: Category='{explicit_prefs['category_pref']}', Nutrient='{explicit_prefs['nutrient_pref']}', Type='{explicit_prefs['veg_non_pref']}'
    Meal Recommendations (Ranked by Score):
    {recs_data.to_string(index=False)}
    ---
    """
    try:
        chat_completion = groq_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": custom_prompt},
            ],
            temperature=0.6,
        )
        return chat_completion.choices[0].message.content
    except APIError as e:
        return f"Groq API Error: Failed to generate summary. Details: {e}"
    except Exception as e:
        return f"An unexpected error occurred during API call: {e}"

# Chatbot function
def get_chatbot_response(chat_history, user_profile, explicit_prefs, recommendations_df):
    """
    Gets a response from the LLM based on the current chat history and context.
    """
    if user_profile and (recommendations_df is not None and not recommendations_df.empty):
        recs_data = recommendations_df[['Name', 'Diet', 'description', 'ML_Score']].copy()
        system_prompt = f"""
        You are a professional, motivating nutritionist acting as a chatbot.
        The user has just received a list of meal recommendations based on their profile.
        Your job is to answer their follow-up questions about these meals, their diet, or their health goals.
        Use the provided context to give accurate and relevant answers.
        
        --- CONTEXT DATA ---
        User Profile:
        - Goal: {user_profile['goal']} (BMI: {user_profile['bmi_category']})
        - Prioritized Diets: {', '.join(user_profile['required_diets'])}
        - Explicit Preferences: Category='{explicit_prefs.get('category_pref', 'N/A')}', Nutrient='{explicit_prefs.get('nutrient_pref', 'N/A')}', Type='{explicit_prefs.get('veg_non_pref', 'N/A')}'

        Meal Recommendations (Ranked by Score):
        {recs_data.to_string(index=False)}
        ---
        """
    else:
        system_prompt = f"""
        You are a professional, motivating nutritionist acting as a chatbot.
        Your job is to answer general questions about nutrition, diet, and health.
        The user has not generated any specific meal recommendations yet.
        Encourage them to fill out their profile and use the 'Meal Recommender' tab if they ask for recommendations.
        Be helpful and supportive.
        
        --- CURRENT USER PREFERENCES (from sidebar, if any) ---
        - Explicit Preferences: Category='{explicit_prefs.get('category_pref', 'N/A')}', Nutrient='{explicit_prefs.get('nutrient_pref', 'N/A')}', Type='{explicit_prefs.get('veg_non_pref', 'N/A')}'
        ---
        """
    
    messages_to_send = [
        {"role": "system", "content": system_prompt}
    ] + chat_history 

    try:
        chat_completion = groq_client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages_to_send,
            temperature=0.6,
        )
        return chat_completion.choices[0].message.content
    except APIError as e:
        return f"Groq API Error: Failed to get response. Details: {e}"
    except Exception as e:
        return f"An unexpected error occurred during API call: {e}"


# --- 3. Recommendation Functions (Unchanged) ---
def recommend_with_decision_tree(user_metrics, explicit_prefs, top_n=10):
    user_profile = get_profile_from_metrics(
        user_metrics['actual_weight'],
        user_metrics['dream_weight'],
        user_metrics['heart_rate'],
        user_metrics['bmi']
    )
    prediction_df = df_meals.copy()
    required_diets = set(user_profile['required_diets'])
    user_cat = explicit_prefs.get('category_pref', '').lower()
    user_nut = explicit_prefs.get('nutrient_pref', '').lower()
    user_veg = explicit_prefs.get('veg_non_pref', '').lower()
    user_goal = user_profile['goal']
    
    prediction_df['meal_catagory'] = prediction_df['catagory'].str.lower()
    prediction_df['meal_nutrient'] = prediction_df['Nutrient'].str.lower()
    prediction_df['meal_veg_non'] = prediction_df['Veg_Non'].str.lower()
    
    prediction_df['pref_catagory'] = user_cat
    prediction_df['pref_nutrient'] = user_nut
    prediction_df['pref_veg_non'] = user_veg
    prediction_df['user_goal'] = user_goal
    
    def get_match_count(meal_diet_string):
        meal_diets = set(meal_diet_string.lower().split())
        return len(meal_diets.intersection(required_diets))
        
    prediction_df['diet_match_count'] = prediction_df['Diet'].apply(get_match_count)
    
    feature_cols = [
        'meal_catagory', 'meal_nutrient', 'meal_veg_non',
        'pref_catagory', 'pref_nutrient', 'pref_veg_non', 
        'user_goal', 'diet_match_count'
    ]
    X_predict = prediction_df[feature_cols]
    
    probabilities = ml_model.predict_proba(X_predict)
    prediction_df['ML_Score'] = probabilities[:, 1]
    
    final_recs = prediction_df.sort_values(
        by='ML_Score', 
        ascending=False
    ).head(top_n)
    
    return final_recs, user_profile

def get_content_based_recommendations(meal_name, top_n=5):
    try:
        idx = indices[meal_name]
    except KeyError:
        st.error(f"Error: Meal '{meal_name}' not found in indices.")
        return pd.DataFrame()
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1] 
    meal_indices = [i[0] for i in sim_scores]
    return df_meals.iloc[meal_indices]


# --- 4. Streamlit UI Layout (Sidebar - MODIFIED) ---
with st.sidebar:
    st.header("🎯 Your Health Profile")
    actual_weight = st.number_input("Current Weight (kg)", min_value=30.0, max_value=200.0, value=70.0, step=0.5)
    dream_weight = st.number_input("Dream Weight (kg)", min_value=30.0, max_value=200.0, value=65.0, step=0.5)
    height_m = st.number_input("Height (meters)", min_value=1.0, max_value=2.5, value=1.75, step=0.01)
    heart_rate = st.number_input("Heart Rate (BPM)", min_value=40, max_value=200, value=75, step=1)
    bmi = actual_weight / (height_m ** 2)
    st.metric("Calculated BMI", f"{bmi:.2f}")
    user_profile = get_profile_from_metrics(actual_weight, dream_weight, heart_rate, bmi)
    st.info(f"**Primary Goal:** {user_profile['goal']} | **BMI:** {user_profile['bmi_category']}")
    st.header("⚙️ Additional Preferences")
    veg_non_pref = st.radio("Dietary Type", options=['veg', 'non-veg'])
    category_pref = ''
    nutrient_pref = ''
    if user_profile['goal'] == 'Weight Loss':
        st.subheader("Weight Loss Strategy:")
        loss_strategy = st.radio("How aggressive?", ["Moderate (Recommended)", "Aggressive (Difficult Cut)"], 0)
        if loss_strategy == "Aggressive (Difficult Cut)":
            category_pref = st.selectbox("Focus on Meal Category", options=[''] + ['salad', 'soup', 'chilli', 'barley'])
            nutrient_pref = st.selectbox("Prioritize Nutrient", options=[''] + ['fiber', 'protien'])
        else:
            category_pref = st.selectbox("Preferred Meal Category", options=[''] + meal_categories)
            nutrient_pref = st.selectbox("Preferred Primary Nutrient", options=[''] + ['fiber', 'protien', 'vitamin_a', 'vitamin_c'])
    elif user_profile['goal'] == 'Weight Gain':
        st.subheader("Weight Gain Strategy:")
        gain_strategy = st.radio("What type of gain?", ["Muscle Gain (High Protein)", "General Weight Gain (Calorie Surplus)"], 0)
        if gain_strategy == "Muscle Gain (High Protein)":
            category_pref = st.selectbox("Focus on Meal Category", options=[''] + ['baked', 'chilli', 'curry'])
            nutrient_pref = st.selectbox("Prioritize Nutrient", options=[''] + ['protien', 'carb'])
        else:
            category_pref = st.selectbox("Preferred Meal Category", options=[''] + meal_categories)
            nutrient_pref = st.selectbox("Preferred Primary Nutrient", options=[''] + ['protien', 'carb', 'fat'])
   # --- Find this 'else' block in your app.py sidebar ---
    
    else: # This is the Maintenance section
        st.subheader("Maintenance Strategy:")
        maint_strategy = st.radio(
            "What is your primary focus for maintenance?",
            ["Balanced Nutrition (Default)", "Focus on Heart Health", "Focus on Nutrient Density"], 
            index=0,
            help="Choose a strategy to help us narrow down the best meals for you."
        )
        
        if maint_strategy == "Balanced Nutrition (Default)":
            st.markdown("Focus on variety and macronutrient balance.")
            # We still give all categories, but a curated nutrient list
            category_pref = st.selectbox(
                "Preferred Meal Category (Optional)", 
                options=[''] + meal_categories 
            ) 
            nutrient_pref = st.selectbox(
                "Preferred Primary Nutrient", 
                options=[''] + ['protien', 'fiber', 'carb', 'fat'],
                help="Select your preferred macronutrient."
            )
        
        elif maint_strategy == "Focus on Heart Health":
            st.markdown("Prioritizes meals aligned with heart-healthy diets (e.g., DASH, Low Sodium).")
            # Curated lists based on what's good for heart health
            category_pref = st.selectbox(
                "Focus on Meal Category", 
                options=[''] + ['salad', 'soup', 'barley', 'wrap'] 
            ) 
            nutrient_pref = st.selectbox(
                "Prioritize Nutrient", 
                options=[''] + ['fiber', 'vitamin_a', 'vitamin_c']
            )
        
        elif maint_strategy == "Focus on Nutrient Density":
            st.markdown("Prioritizes meals rich in protein, fiber, and vitamins.")
            # Curated lists for nutrient-dense options
            category_pref = st.selectbox(
                "Focus on Meal Category", 
                options=[''] + ['chilli', 'curry', 'salad', 'soup'] 
            ) 
            nutrient_pref = st.selectbox(
                "Prioritize Nutrient", 
                options=[''] + ['protien', 'fiber', 'vitamin_c', 'vitamin_a']
            )
            # VVV ADD THIS LINE BACK VVV
    top_n = st.slider("Number of Recommendations", min_value=5, max_value=25, value=10)

    # --- CHATBOT UI MOVED TO SIDEBAR ---
    st.markdown("---")

# --- The rest of your sidebar code (top_n, chatbot) remains unchanged ---

    # --- CHATBOT UI MOVED TO SIDEBAR ---
    st.markdown("---")
    st.header("💬 AI Nutritionist")

    if not LLM_ACTIVE:
        st.error("Chatbot features are disabled.")
    else:
        # Create a scrollable container for the chat history
        chat_container = st.container(height=400) # Fixed height
        for message in st.session_state.messages:
            with chat_container.chat_message(message["role"]):
                st.markdown(message["content"])

        # Check if the last message was from the user, if so, get a response
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            with chat_container.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # We need to pass the *current* sidebar-defined prefs
                    current_explicit_prefs = {
                        'category_pref': category_pref,
                        'nutrient_pref': nutrient_pref,
                        'veg_non_pref': veg_non_pref
                    }
                    response = get_chatbot_response(
                        chat_history=st.session_state.messages,
                        user_profile=st.session_state.final_user_profile,
                        explicit_prefs=current_explicit_prefs, 
                        recommendations_df=st.session_state.recommendations_df
                    )
                    st.markdown(response)
            # Add the assistant's response to the state
            st.session_state.messages.append({"role": "assistant", "content": response})

        # Get new user input at the bottom of the sidebar
        if prompt := st.chat_input("Ask me anything..."):
            # Add the user's new message to the state
            st.session_state.messages.append({"role": "user", "content": prompt})
            # Rerun the script. This will:
            # 1. Redraw the chat_container with the new user message
            # 2. Trigger the `if st.session_state.messages[-1]["role"] == "user":` block above
            st.rerun()

# --- 5. Main App Display Area (NOW WITH 2 TABS) ---

st.title("🍽️ Intelligent Meal Recommender")
st.markdown("<h3>Achieve your health goals with personalized meal recommendations!</h3>", unsafe_allow_html=True)

# Create 2 Tabs
tab1, tab2 = st.tabs(["🚀 Meal Recommender", "⚙️ About the Model"])

# --- TAB 1: The Recommender App ---
with tab1:
    st.header("Custom AI Analysis")
    DEFAULT_PROMPT = "Write a professional, encouraging summary of the meal recommendations. Focus on how the top 3 meals directly support the user's primary health goal and chosen strategy (e.g., 'Aggressive Cut'). Do not include the Final_Score or Diet column in the output text."
    custom_prompt = st.text_area("Your Custom Prompt for the AI:", value=DEFAULT_PROMPT, height=150)

    # Define metrics and prefs from the sidebar *before* the button
    user_input_metrics = {
        'actual_weight': actual_weight,
        'dream_weight': dream_weight,
        'heart_rate': heart_rate,
        'bmi': bmi
    }
    explicit_user_prefs = {
        'category_pref': category_pref,
        'nutrient_pref': nutrient_pref,
        'veg_non_pref': veg_non_pref
    }

    st.markdown("---") 
    if st.button("Generate My Personalized Recommendations", type="primary"):
        
        if category_pref == '' or nutrient_pref == '':
            st.warning("Please make sure to select a Meal Category and Nutrient based on your strategy.")
            st.session_state.recommendations_generated = False
        else:
            with st.spinner('Running ML model to find your personalized meal plan...'):
                st.session_state.recommendations_df, st.session_state.final_user_profile = recommend_with_decision_tree(
                    user_input_metrics, 
                    explicit_user_prefs, 
                    top_n
                )
            
            if st.session_state.recommendations_df.empty or st.session_state.recommendations_df['ML_Score'].max() == 0:
                st.warning("Sorry, we couldn't find any meals matching all your criteria. Try adjusting your preferences slightly!")
                st.session_state.recommendations_generated = False
            else:
                st.session_state.recommendations_generated = True
                st.session_state.messages = [] # Reset chat history
                st.success("Success! Your results are below. The AI Chatbot in the sidebar is now aware of them.")
                st.rerun() # Rerun to update the chat's context

    if st.session_state.recommendations_generated:
        st.markdown("---")
        st.header("Your Personalized Results")

        with st.expander("📝 AI-Generated Meal Analysis", expanded=True):
            if LLM_ACTIVE:
                with st.spinner('Asking Groq to generate analysis...'):
                    llm_summary = generate_llm_summary(
                        st.session_state.recommendations_df, 
                        st.session_state.final_user_profile, 
                        explicit_user_prefs,
                        custom_prompt
                    )
                st.markdown(llm_summary)
            else:
                st.error("LLM features are disabled due to missing/invalid GROQ_API_KEY. Please check your .env file.")
            
        with st.expander(f"📈 Your Top {len(st.session_state.recommendations_df)} Personalized Recommendations", expanded=True):
            display_cols = ['Name', 'catagory', 'Nutrient', 'Veg_Non', 'Price', 'Diet', 'ML_Score']
            st.dataframe(
                st.session_state.recommendations_df[display_cols].style.highlight_max(subset=['ML_Score'], color='#5cb85c', axis=0),
                use_container_width=True
            )
            csv = st.session_state.recommendations_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Download Recommendations as CSV",
                data=csv,
                file_name=f"meal_recommendations_{st.session_state.final_user_profile['goal']}.csv",
                mime="text/csv",
                key='download-csv'
            )
        
        with st.expander("🔍 Find Similar Meals (Content-Based)"):
            st.info("Select one of your recommended meals to find 5 other meals with similar ingredients and descriptions.")
            if not st.session_state.recommendations_df.empty:
                selected_meal_name = st.selectbox(
                    "Select a meal from your list:", 
                    options=st.session_state.recommendations_df['Name']
                )
                if st.button(f"Find meals similar to '{selected_meal_name}'"):
                    with st.spinner(f"Searching for meals similar to {selected_meal_name}..."):
                        similar_meals_df = get_content_based_recommendations(selected_meal_name)
                        if not similar_meals_df.empty:
                            st.markdown(f"**Meals similar to {selected_meal_name}:**")
                            st.dataframe(similar_meals_df[['Name', 'catagory', 'Nutrient', 'description']], use_container_width=True)
                        else:
                            st.warning("Could not find any similar meals.")
            else:
                st.warning("No recommendations available to find similar meals.")


# --- TAB 2: The Model Explanation Page (Unchanged) ---
with tab2:
    st.header("⚙️ Model Performance & Explainability (XAI)")
    st.markdown("""
    This app uses a `DecisionTreeClassifier` trained on over 3.5 million synthetic data points. 
    It was trained to learn the "expert" rules defined in our original scoring logic.
    Here's how well it learned to mimic that logic on an unseen test set of ~718,000 samples.
    """)
    
    if metrics:
        st.subheader("Classification Report")
        st.dataframe(metrics['classification_report'])
        st.markdown("""
        **Key Takeaways:**
        - **Overall Accuracy (0.9861):** The model is correct 98.6% of the time.
        - **Class 1 (Recommend) Precision (1.00):** When the model *does* recommend a meal, it's 100% confident it matches the expert rules.
        - **Class 1 (Recommend) Recall (0.79):** The model successfully finds 79% of all "good" meals. It's slightly conservative, which is good.
        """)
        
        st.subheader("Confusion Matrix")
        st.image(metrics['confusion_matrix_path'], 
                 caption="How the model performed on the test data.")
        st.markdown("""
        - **Top-Left (True Negative):** 669,596 meals were correctly *rejected*.
        - **Bottom-Right (True Positive):** 38,129 meals were correctly *recommended*.
        - **Bottom-Left (False Negative):** 10,135 "good" meals were *missed* by the model (This is the 21% from our Recall score).
        - **Top-Right (False Positive):** 0 meals were *incorrectly* recommended.
        """)
        
        st.subheader("Top 20 Most Important Features")
        df_imp = metrics['feature_importances'].set_index('feature')
        st.bar_chart(df_imp)
        st.markdown("""
        This chart shows what the model "looks at" most when making a decision. 
        As you can see, **`diet_match_count`** is the most important feature.
        The other top features are all related to direct matches between the user's preferences (e.g., `pref_catagory_...`) and the meal's attributes (e.g., `meal_catagory_...`). 
        **This proves the model successfully learned our original expert rules from the raw data!**
        """)
    else:
        st.error("Model metrics file not found. Please run `train_decision_tree.py` again.")