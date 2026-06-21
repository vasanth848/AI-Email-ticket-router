import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Training Data (Examples for the AI to learn from)
training_emails = [
    "My screen is blank and the app keeps crashing",
    "How do I reset my password and log into my account?",
    "I want a refund because the item arrived broken",
    "The software throws an error every time I click save",
    "Can you update my billing address on the profile page?",
    "Please cancel my order and return my money",
    "Is there a way to unlock my profile? It says disabled.",
    "The page is loading forever and giving a 404 error",
    "I got double charged on my credit card"
]

categories = [
    "Technical Issue",
    "Account Access",
    "Billing/Refund",
    "Technical Issue",
    "Account Access",
    "Billing/Refund",
    "Account Access",
    "Technical Issue",
    "Billing/Refund"
]

# 2. Text Processing & Vectorization
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(training_emails)

# 3. Train the Model
ai_model = MultinomialNB()
ai_model.fit(X_train, categories)

# 4. Interactive Live Loop
print("=" * 50)
print("🤖 AI Support Ticket Router is Active!")
print("Type your support issue below to let the AI classify it.")
print("(Type 'exit' to quit the program)")
print("=" * 50)

while True:
    user_input = input("\\nEnter customer message: ")

    if user_input.lower() == 'exit':
        print("\\nShutting down AI Router. Goodbye!")
        break

    if not user_input.strip():
        print("Please type something!")
        continue

    X_new = vectorizer.transform([user_input])

    prediction = ai_model.predict(X_new)[0]

    probabilities = ai_model.predict_proba(X_new)[0]
    max_prob = np.max(probabilities) * 100

    print(f"👉 AI Decision: [{prediction}] (Confidence: {max_prob:.1f}%)")
