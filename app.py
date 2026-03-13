import streamlit as st
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("Dataset .csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')

# Features
features = df[['cuisines','price_range','aggregate_rating','city']]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['cuisines','price_range','city']),
        ('num', 'passthrough', ['aggregate_rating'])
    ]
)

feature_matrix = preprocessor.fit_transform(features)

# Recommendation function
def recommend_restaurants(user_preferences, top_n=5):

    user_df = pd.DataFrame([user_preferences])
    user_vector = preprocessor.transform(user_df)

    similarity_scores = cosine_similarity(user_vector, feature_matrix)

    top_indices = similarity_scores[0].argsort()[::-1][:top_n]

    return df.iloc[top_indices]


# UI
st.title("🍽️ Restaurant Recommendation System")

# Dropdown values from dataset
cuisine = st.selectbox("Select Cuisine", sorted(df['cuisines'].dropna().unique()))
city = st.selectbox("Select City", sorted(df['city'].dropna().unique()))
price = st.selectbox("Price Range", sorted(df['price_range'].dropna().unique()))

rating = st.slider("Minimum Rating", 1.0, 5.0, 3.0)

# Button
if st.button("Recommend Restaurants"):

    user_input = {
        "cuisines": cuisine,
        "price_range": price,
        "aggregate_rating": rating,
        "city": city
    }

    recommendations = recommend_restaurants(user_input)

    if len(recommendations) > 0:

        st.success("Top Recommended Restaurants")

        for i,row in recommendations.iterrows():

            st.write("🍴", row.get("restaurant_name","Restaurant"))
            st.write("Cuisine:", row["cuisines"])
            st.write("City:", row["city"])
            st.write("Rating:", row["aggregate_rating"])
            st.write("Price Range:", row["price_range"])
            st.write("---")

    else:
        st.warning("No restaurants found. Try different filters.")