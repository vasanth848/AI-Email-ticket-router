import streamlit as st
import numpy as np
import pandas as pd
import imaplib
import email
from email.header import decode_header
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Set up page configurations
st.set_page_config(page_title="Worksbot AI Email Router", page_icon="🤖", layout="wide")

# --- CSS Styling for Professional Interface ---
st.markdown("""
<style>
    .main-title { font-size: 28px; font-weight: bold; color: #1E3A8A; margin-bottom: 5px; }
    .sub-title { font-size: 16px; color: #4B5563; margin-bottom: 25px; }
    .metric-card { background-color: #F3F4F6; padding: 15px; border-radius: 8px; border-left: 5px solid #3B82F6; }
    .metric-val { font-size: 24px; font-weight: bold; color: #111827; }
    .metric-lbl { font-size: 14px; color: #6B7280; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🤖 Worksbot AI-Driven Email Router & Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">A live demonstration of automated ticket routing using machine learning pipelines for Fresher/Trainee Developer Cohort.</div>', unsafe_allow_html=True)

# --- 1. Train AI Model Automatically Behind the Scenes ---
@st.cache_resource
def train_ai_model():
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
        "Technical Issue", "Account Access", "Billing/Refund",
        "Technical Issue", "Account Access", "Billing/Refund",
        "Account Access", "Technical Issue", "Billing/Refund"
    ]
    
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(training_emails)
    model = MultinomialNB()
    model.fit(X_train, categories)
    return vectorizer, model

vectorizer, ai_model = train_ai_model()

# --- Sidebar Controls ---
st.sidebar.header("🔑 Office Email Server Setup")
st.sidebar.markdown("Configure a dummy email inbox to pull and route live entries.")

email_user = st.sidebar.text_input("Gmail Address", placeholder="example@gmail.com")
email_pass = st.sidebar.text_input("Google App Password", type="password", placeholder="16-character code")
fetch_btn = st.sidebar.button("📥 Fetch & Route Emails")

# Initialize session state for mock database tracking
if 'processed_tickets' not in st.session_state:
    st.session_state.processed_tickets = [
        {"Subject": "App crashes on login", "Category": "Technical Issue", "Confidence": "94.5%"},
        {"Subject": "Charged twice last month", "Category": "Billing/Refund", "Confidence": "89.1%"},
        {"Subject": "Cannot update password", "Category": "Account Access", "Confidence": "91.2%"}
    ]

# --- 2. Live Email Fetching Logic ---
if fetch_btn:
    if not email_user or not email_pass:
        st.sidebar.error("❌ Please provide both email credentials.")
    else:
        with st.spinner("Connecting securely to inbox..."):
            try:
                # Establish IMAP connection
                mail = imaplib.IMAP4_SSL("imap.gmail.com")
                mail.login(email_user, email_pass)
                mail.select("inbox")
                
                # Search unread messages
                status, messages = mail.search(None, 'UNSEEN')
                email_ids = messages[0].split()
                
                if not email_ids:
                    st.sidebar.info("📭 No new unread emails found in inbox.")
                else:
                    new_count = 0
                    # Read up to the last 3 unread emails
                    for e_id in email_ids[-3:]:
                        status, msg_data = mail.fetch(e_id, '(RFC822)')
                        for response_part in msg_data:
                            if isinstance(response_part, tuple):
                                msg = email.message_from_bytes(response_part[1])
                                subject, encoding = decode_header(msg["Subject"])[0]
                                if isinstance(subject, bytes):
                                    subject = subject.decode(encoding or "utf-8")
                                
                                # Process through ML model pipeline
                                X_new = vectorizer.transform([subject])
                                pred = ai_model.predict(X_new)[0]
                                prob = np.max(ai_model.predict_proba(X_new)[0]) * 100
                                
                                # Save record
                                st.session_state.processed_tickets.insert(0, {
                                    "Subject": subject,
                                    "Category": pred,
                                    "Confidence": f"{prob:.1f}%"
                                })
                                new_count += 1
                    st.sidebar.success(f"🎉 Successfully pulled and sorted {new_count} emails!")
                mail.logout()
            except Exception as e:
                st.sidebar.error(f"❌ Connection Failed: {str(e)}")

# --- 3. Dashboard Grid Analytics UI ---
df = pd.DataFrame(st.session_state.processed_tickets)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(df)}</div><div class="metric-lbl">Total Automated Classifications</div></div>', unsafe_allow_html=True)
with col2:
    tech_count = len(df[df['Category'] == 'Technical Issue'])
    st.markdown(f'<div class="metric-card"><div class="metric-val">{tech_count}</div><div class="metric-lbl">Technical Route Queue</div></div>', unsafe_allow_html=True)
with col3:
    billing_count = len(df[df['Category'] == 'Billing/Refund'])
    st.markdown(f'<div class="metric-card"><div class="metric-val">{billing_count}</div><div class="metric-lbl">Finance/Billing Queue</div></div>', unsafe_allow_html=True)

st.markdown("### 📊 Metrics Summary & Live Pipeline Logs")
col_chart, col_table = st.columns([1, 2])

with col_chart:
    if not df.empty:
        cat_counts = df['Category'].value_counts()
        st.bar_chart(cat_counts)

with col_table:
    st.dataframe(df, use_container_width=True)

# --- 4. Interactive Live Playground Test Box ---
st.markdown("---")
st.markdown("### 🧪 Manual Pipeline Simulation Playground")
st.write("Don't have a dummy email ready? Simulate an incoming email text live:")
user_test_input = st.text_input("Type an example email subject here line (e.g. 'Help me change my billing info')")

if user_test_input:
    X_test = vectorizer.transform([user_test_input])
    test_pred = ai_model.predict(X_test)[0]
    test_prob = np.max(ai_model.predict_proba(X_test)[0]) * 100
    
    st.info(f"🔮 **AI Routing Tag:** `{test_pred}` | **Certainty Metric:** `{test_prob:.1f}%`")
