import re
import math
import os
import pandas as pd
from collections import defaultdict
from sklearn.model_selection import train_test_split
from flask import Flask, request, jsonify, session, redirect, url_for
from flask_cors import CORS

# Google API Libraries
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build

# --- Naive Bayes Classifier Code (Unchanged) ---
class NaiveBayesSpamDetector:
    def __init__(self):
        self.spam_word_counts = defaultdict(int)
        self.not_spam_word_counts = defaultdict(int)
        self.spam_emails = 0
        self.not_spam_emails = 0
        self.vocabulary = set()
        self.total_spam_words = 0
        self.total_not_spam_words = 0
        self.p_spam = 0.0
        self.p_not_spam = 0.0
        self.spam_word_probabilities = defaultdict(float)
        self.not_spam_word_probabilities = defaultdict(float)

    def _preprocess_text(self, text):
        if not isinstance(text, str):
            text = str(text) # Ensure text is a string
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()

    def train(self, emails):
        # Reset counts for retraining
        self.spam_word_counts = defaultdict(int)
        self.not_spam_word_counts = defaultdict(int)
        self.spam_emails = 0
        self.not_spam_emails = 0
        self.vocabulary = set()
        self.total_spam_words = 0
        self.total_not_spam_words = 0
        
        for text, label in emails:
            words = self._preprocess_text(text)
            if label == 'spam':
                self.spam_emails += 1
                for word in words:
                    self.spam_word_counts[word] += 1
                    self.total_spam_words += 1
                    self.vocabulary.add(word)
            else:
                self.not_spam_emails += 1
                for word in words:
                    self.not_spam_word_counts[word] += 1
                    self.total_not_spam_words += 1
                    self.vocabulary.add(word)
        self._calculate_probabilities()

    def _calculate_probabilities(self):
        total_emails = self.spam_emails + self.not_spam_emails
        if total_emails == 0: return
        self.p_spam = self.spam_emails / total_emails
        self.p_not_spam = self.not_spam_emails / total_emails
        
        vocab_size = len(self.vocabulary)
        if self.total_spam_words == 0 or self.total_not_spam_words == 0:
            print("Warning: One class has no words. Model may be unreliable.")
            return

        for word in self.vocabulary:
            # Add-1 Laplace Smoothing
            self.spam_word_probabilities[word] = (self.spam_word_counts[word] + 1) / (self.total_spam_words + vocab_size)
            self.not_spam_word_probabilities[word] = (self.not_spam_word_counts[word] + 1) / (self.total_not_spam_words + vocab_size)

    def predict(self, text):
        words = self._preprocess_text(text)
        
        log_p_spam = math.log(self.p_spam if self.p_spam > 0 else 1e-10)
        log_p_not_spam = math.log(self.p_not_spam if self.p_not_spam > 0 else 1e-10)
        
        vocab_size = len(self.vocabulary)

        for word in words:
            spam_prob = self.spam_word_probabilities.get(word, (1 / (self.total_spam_words + vocab_size)))
            not_spam_prob = self.not_spam_word_probabilities.get(word, (1 / (self.total_not_spam_words + vocab_size)))
            
            log_p_spam += math.log(spam_prob)
            log_p_not_spam += math.log(not_spam_prob)
            
        return "Spam" if log_p_spam > log_p_not_spam else "Not Spam"

# --- Model Evaluation Function (Unchanged) ---
def evaluate_model(detector, test_data):
    print("------------------------------------------------------")
    print("     Naive Bayes Model Performance Report     ")
    print("------------------------------------------------------")
    
    tp = 0  # True Positive
    tn = 0  # True Negative
    fp = 0  # False Positive
    fn = 0  # False Negative
    
    for text, actual_label in test_data:
        prediction = detector.predict(text).lower()
        
        if actual_label == 'spam' and prediction == 'spam':
            tp += 1
        elif actual_label == 'not_spam' and prediction == 'not spam':
            tn += 1
        elif actual_label == 'not_spam' and prediction == 'spam':
            fp += 1
        elif actual_label == 'spam' and prediction == 'not spam':
            fn += 1
            
    print(f"Test Set Size: {len(test_data)} emails")
    print("\n--- Confusion Matrix ---")
    print(f"True Positives (TP): {tp} (Correctly identified as Spam)")
    print(f"True Negatives (TN): {tn} (Correctly identified as Not Spam)")
    print(f"False Positives (FP): {fp} (Incorrectly identified as Spam)")
    print(f"False Negatives (FN): {fn} (Incorrectly identified as Not Spam)")
    
    total = tp + tn + fp + fn
    if total == 0:
        print("\nNo data to evaluate.")
        return

    # --- Calculate Metrics ---
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n--- Performance Metrics ---")
    print("\n1. Accuracy: (TP + TN) / (TP + TN + FP + FN)")
    print(f"   = ({tp} + {tn}) / ({tp} + {tn} + {fp} + {fn}) = {accuracy:.4f} or {accuracy*100:.2f}%")
    print("   (How often the model is correct overall)")

    print("\n2. Precision: TP / (TP + FP)")
    print(f"   = {tp} / ({tp} + {fp}) = {precision:.4f} or {precision*100:.2f}%")
    print("   (Of all emails predicted as 'Spam', how many were actually 'Spam')")

    print("\n3. Recall (Sensitivity): TP / (TP + FN)")
    print(f"   = {tp} / ({tp} + {fn}) = {recall:.4f} or {recall*100:.2f}%")
    print("   (Of all actual 'Spam' emails, how many did the model correctly find)")

    print("\n4. F1-Score: 2 * (Precision * Recall) / (Precision + Recall)")
    print(f"   = 2 * ({precision:.4f} * {recall:.4f}) / ({precision:.4f} + {recall:.4f}) = {f1_score:.4f}")
    print("   (The harmonic mean of Precision and Recall; a good single score for performance)")
    print("------------------------------------------------------\n")


# --- NEW: Function to load, split, train, and evaluate from CSV ---
def load_and_evaluate_from_csv(csv_path='spam.csv'):
    print(f"Loading dataset from {csv_path}...")
    try:
        # Read the CSV file. This dataset uses 'latin-1' encoding.
        df = pd.read_csv(csv_path, encoding='latin-1')
        
        # Keep only the columns we need: 'v1' (label) and 'v2' (text)
        df = df[['v1', 'v2']]
        df.columns = ['label', 'text']
        
        # Convert 'ham' to 'not_spam' for consistency
        df['label'] = df['label'].map({'ham': 'not_spam', 'spam': 'spam'})
        
        print(f"Dataset loaded: {len(df)} total emails.")
        
        # Split data into training and testing sets (80% train, 20% test)
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
        
        # Convert DataFrames to the list format our model expects: [(text, label), ...]
        training_data = list(zip(train_df['text'], train_df['label']))
        test_data = list(zip(test_df['text'], test_df['label']))
        
        print(f"Training model on {len(training_data)} emails...")
        detector.train(training_data)
        print("Spam detector trained.")
        
        print(f"Evaluating model on {len(test_data)} unseen emails...")
        evaluate_model(detector, test_data)
        
    except FileNotFoundError:
        print(f"ERROR: '{csv_path}' not found.")
        print("Please download the dataset from Kaggle and place it in the backend folder.")
        # Fallback to old training data if CSV is not found
        print("Falling back to small hardcoded dataset...")
        training_data = [("WINNER!! ...", "spam"), ("Hey, are we still on...", "not_spam")] # (Simplified)
        test_data = [("URGENT! Your prize...", "spam"), ("Final reminder...", "not_spam")] # (Simplified)
        detector.train(training_data)
        evaluate_model(detector, test_data)
    except Exception as e:
        print(f"An error occurred while loading or training data: {e}")

# --- Flask API & Google OAuth Setup ---
app = Flask(__name__)
CORS(app, supports_credentials=True)
app.secret_key = os.urandom(24) 

CLIENT_SECRETS_FILE = "credentials.json"
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
REDIRECT_URI = "http://localhost:5000/callback"

# Initialize the spam detector
detector = NaiveBayesSpamDetector()

# --- Train and evaluate the model ONCE when the app starts ---
load_and_evaluate_from_csv()


# --- API Endpoints (Unchanged) ---
@app.route('/login')
def login():
    flow = Flow.from_client_secrets_file(CLIENT_SECRETS_FILE, scopes=SCOPES, redirect_uri=REDIRECT_URI)
    authorization_url, state = flow.authorization_url(access_type='offline', include_granted_scopes='true')
    session['state'] = state
    return redirect(authorization_url)

@app.route('/callback')
def callback():
    state = session['state']
    flow = Flow.from_client_secrets_file(CLIENT_SECRETS_FILE, scopes=SCOPES, state=state, redirect_uri=REDIRECT_URI)
    authorization_response = request.url
    flow.fetch_token(authorization_response=authorization_response)
    credentials = flow.credentials
    session['credentials'] = {
        'token': credentials.token,
        'refresh_token': credentials.refresh_token,
        'token_uri': credentials.token_uri,
        'client_id': credentials.client_id,
        'client_secret': credentials.client_secret,
        'scopes': credentials.scopes
    }
    return redirect("http://localhost:5173/")

@app.route('/check_session')
def check_session():
    return jsonify({'logged_in': 'credentials' in session})

@app.route('/logout', methods=['POST'])
def logout():
    session.pop('credentials', None)
    return jsonify({'status': 'logged_out'})

@app.route('/fetch-emails')
def fetch_emails():
    if 'credentials' not in session:
        return jsonify({'error': 'User not authenticated'}), 401
    
    from google.oauth2.credentials import Credentials
    credentials = Credentials(**session['credentials'])
    
    try:
        service = build('gmail', 'v1', credentials=credentials)
        results = service.users().messages().list(userId='me', maxResults=10, labelIds=['INBOX']).execute()
        messages = results.get('messages', [])
        
        email_list = []
        for msg in messages:
            msg_data = service.users().messages().get(userId='me', id=msg['id']).execute()
            payload = msg_data['payload']
            headers = payload['headers']
            
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
            snippet = msg_data['snippet']
            
            text_to_check = f"{subject} {snippet}"
            prediction = detector.predict(text_to_check) # Uses the KAGGLE-trained model
            
            email_list.append({
                'id': msg['id'],
                'subject': subject,
                'snippet': snippet,
                'prediction': prediction
            })
            
        return jsonify(email_list)
        
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({'error': 'Failed to fetch emails from Gmail.'}), 500

if __name__ == '__main__':
    os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1' 
    app.run(host='0.0.0.0', port=5000, debug=True)

