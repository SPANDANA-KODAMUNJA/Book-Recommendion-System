import streamlit as st
import numpy as np
import pandas as pd
import pickle

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Book Recommendation System")
st.write("Hybrid Model: SVD + Popularity (Top 10 Recommendations)")

# -------------------------------
# Load Saved Models
# -------------------------------
pivot = pickle.load(open("pivot.pkl", "rb"))
predicted_ratings = pickle.load(open("svd_predictions.pkl", "rb"))
train = pickle.load(open("train_data.pkl", "rb"))

# -------------------------------
# User Input
# -------------------------------
user_id = int(st.number_input("Enter User ID", step=1))

# -------------------------------
# Recommendation Function
# -------------------------------
def recommend_books(user_id, n=10):

    # Existing User → Personalized (SVD)
    if user_id in pivot.index:

        user_idx = list(pivot.index).index(user_id)
        user_predictions = predicted_ratings[user_idx]

        # Remove books already rated by user
        rated_books = pivot.loc[user_id]
        rated_books = rated_books[rated_books > 0].index

        # Sort predictions
        book_indices = np.argsort(user_predictions)[::-1]

        recommendations = []
        for idx in book_indices:
            book = pivot.columns[idx]
            if book not in rated_books:
                recommendations.append(book)
            if len(recommendations) == n:
                break

        st.success("Existing User → Personalized Recommendations")
        return recommendations

    # New User → Popular Books
    else:
        top_books = train.groupby('Book-Title') \
                         .agg({'Book-Rating': ['mean', 'count']})

        top_books.columns = ['Avg Rating', 'Rating Count']

        # Popular threshold > 20
        top_books = top_books[top_books['Rating Count'] > 20] \
                             .sort_values('Avg Rating', ascending=False) \
                             .head(n)

        st.info("New User → Popular Books")
        return list(top_books.index)


# -------------------------------
# Button Action
# -------------------------------
if st.button("Recommend"):

    recommendations = recommend_books(user_id)

    st.subheader("📖 Top 10 Recommended Books:")
    for i, book in enumerate(recommendations, 1):
        st.write(f"{i}. {book}")