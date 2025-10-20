import re
from collections import defaultdict
from flask import Flask, request, jsonify, session, redirect, url_for
from flask_cors import CORS
import os
import base64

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
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text.split()

    def train(self, emails):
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
        for word in self.vocabulary:
            self.spam_word_probabilities[word] = (self.spam_word_counts[word] + 1) / (self.total_spam_words + vocab_size)
            self.not_spam_word_probabilities[word] = (self.not_spam_word_counts[word] + 1) / (self.total_not_spam_words + vocab_size)

    def predict(self, text):
        import math
        words = self._preprocess_text(text)
        log_p_spam = math.log(self.p_spam if self.p_spam > 0 else 1e-10)
        log_p_not_spam = math.log(self.p_not_spam if self.p_not_spam > 0 else 1e-10)
        for word in words:
            if word in self.vocabulary:
                log_p_spam += math.log(self.spam_word_probabilities.get(word, 1e-10))
                log_p_not_spam += math.log(self.not_spam_word_probabilities.get(word, 1e-10))
        return "Spam" if log_p_spam > log_p_not_spam else "Not Spam"

# --- Flask API & Google OAuth Setup ---
app = Flask(__name__)
CORS(app, supports_credentials=True)
app.secret_key = os.urandom(24) # Needed for session management

# Path to your downloaded credentials.json file
CLIENT_SECRETS_FILE = "credentials.json"
SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
REDIRECT_URI = "http://localhost:5000/callback"

# Initialize the spam detector and train it
detector = NaiveBayesSpamDetector()
# (Training data can be expanded for better accuracy)
training_data = [
    ("WINNER!! As a valued network customer you have been selected to receive a £900 prize reward!", "spam"),
    ("Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005.", "spam"),
    ("Urgent! You have won a 1 week FREE membership in our £100,000 Prize Jackpot!", "spam"),
    ("Hey, are we still on for the meeting tomorrow?", "not_spam"),
    ("Please find the attached project report for your review.", "not_spam"),
]
detector.train(training_data)
print("Spam detector trained and ready.")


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
    # Redirect back to the frontend application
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
        # Fetch the most recent 10 emails
        results = service.users().messages().list(userId='me', maxResults=10, labelIds=['INBOX']).execute()
        messages = results.get('messages', [])
        
        email_list = []
        for msg in messages:
            msg_data = service.users().messages().get(userId='me', id=msg['id']).execute()
            payload = msg_data['payload']
            headers = payload['headers']
            
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
            snippet = msg_data['snippet']
            
            # Combine subject and snippet for better prediction
            text_to_check = f"{subject} {snippet}"
            prediction = detector.predict(text_to_check)
            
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
    os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1' # Allows HTTP for local development
    app.run(host='0.0.0.0', port=5000, debug=True)

