import streamlit as st
import pickle

# Load model
model = pickle.load(open('spam_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

# UI
st.title("📩 Spam Email Classifier")
st.write("Check if a message is Spam or Not")

user_input = st.text_area("Enter your message")

if st.button("Predict"):
    if user_input.strip() != "":
        data = vectorizer.transform([user_input])
        result = model.predict(data)[0]

        if result == 1:
            st.error("🚨 Spam Message")
        else:
            st.success("✅ Not Spam")
    else:
        st.warning("Please enter a message")