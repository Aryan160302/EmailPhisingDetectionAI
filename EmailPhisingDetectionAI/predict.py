import joblib

# Load saved models and vectorizer
lr_model = joblib.load('logistic_regression_model.pkl')
rf_model = joblib.load('random_forest_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Function to clean text (same as in main.py)
def preprocess_text(text):
    import re
    text = re.sub(r"http\S+", "", text)  # Remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # Remove special characters
    text = text.lower()  # Convert to lowercase
    return text

# Input email to classify
email_text = input("Enter the email content: ")

# Preprocess and vectorize the email
cleaned_email = preprocess_text(email_text)
email_tfidf = vectorizer.transform([cleaned_email])

# Predict using both models
lr_prediction = lr_model.predict(email_tfidf)
rf_prediction = rf_model.predict(email_tfidf)

# Output the results
print("\n--- Prediction Results ---")
print("Logistic Regression Prediction:", "Phishing" if lr_prediction[0] == 1 else "Legitimate")
print("Random Forest Prediction:", "Phishing" if rf_prediction[0] == 1 else "Legitimate")
