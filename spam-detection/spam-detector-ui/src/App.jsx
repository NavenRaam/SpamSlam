import React, { useState, useEffect } from 'react';

// --- Main App Component ---
export default function App() {
  const [isLoggedIn, setIsLoggedIn] = useState(false);
  const [isLoading, setIsLoading] = useState(true);

  // Check if the user is already logged in when the app loads
  useEffect(() => {
    const checkLoginStatus = async () => {
      try {
        const response = await fetch('http://localhost:5000/check_session', { credentials: 'include' });
        const data = await response.json();
        setIsLoggedIn(data.logged_in);
      } catch (error) {
        console.error("Could not connect to backend to check session", error);
        // Assume logged out if backend is not reachable
        setIsLoggedIn(false);
      } finally {
        setIsLoading(false);
      }
    };
    checkLoginStatus();
  }, []);

  const handleLogout = async () => {
    await fetch('http://localhost:5000/logout', { method: 'POST', credentials: 'include' });
    setIsLoggedIn(false);
  };

  if (isLoading) {
    return <LoadingScreen />;
  }

  return (
    <div className="flex items-center justify-center min-h-screen bg-gray-50 font-sans p-4">
      <div className="w-full max-w-4xl mx-auto p-6 md:p-8 bg-white rounded-2xl shadow-lg">
        <header className="text-center border-b pb-4 mb-6">
          <h1 className="text-4xl font-bold text-gray-800">Email Spam Detector</h1>
          <p className="text-gray-500 mt-2">Scan your Gmail inbox for spam using a Naive Bayes classifier.</p>
        </header>
        
        {isLoggedIn ? (
          <Dashboard onLogout={handleLogout} />
        ) : (
          <LoginScreen />
        )}
      </div>
    </div>
  );
}

// --- Child Components ---

const LoadingScreen = () => (
  <div className="flex items-center justify-center min-h-screen bg-gray-50">
    <div className="text-center">
      <p className="text-xl text-gray-600">Loading...</p>
    </div>
  </div>
);

const LoginScreen = () => (
  <div className="text-center py-12">
    <h2 className="text-2xl font-semibold text-gray-700 mb-4">Welcome!</h2>
    <p className="text-gray-600 mb-8">Please log in with your Google account to scan your recent emails.</p>
    <a
      href="http://localhost:5000/login"
      className="inline-flex items-center px-6 py-3 bg-blue-600 text-white font-semibold rounded-lg shadow-md hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500 transition duration-200"
    >
      <svg className="w-5 h-5 mr-3" viewBox="0 0 48 48">
        <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"></path>
        <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"></path>
        <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"></path>
        <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.82l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"></path>
        <path fill="none" d="M0 0h48v48H0z"></path>
      </svg>
      Login with Google
    </a>
  </div>
);

const Dashboard = ({ onLogout }) => {
  const [emails, setEmails] = useState([]);
  const [isScanning, setIsScanning] = useState(false);
  const [error, setError] = useState(null);

  const fetchAndScanEmails = async () => {
    setIsScanning(true);
    setError(null);
    setEmails([]);
    try {
      const response = await fetch('http://localhost:5000/fetch-emails', { credentials: 'include' });
      if (!response.ok) {
        throw new Error('Failed to fetch emails. Your session might have expired.');
      }
      const data = await response.json();
      setEmails(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsScanning(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex justify-between items-center">
        <h2 className="text-2xl font-semibold text-gray-700">Inbox Scanner</h2>
        <button
          onClick={onLogout}
          className="px-4 py-2 bg-gray-200 text-gray-800 font-semibold rounded-lg hover:bg-gray-300 transition duration-200"
        >
          Logout
        </button>
      </div>
      <div className="text-center">
        <button
          onClick={fetchAndScanEmails}
          disabled={isScanning}
          className="px-8 py-3 bg-green-600 text-white font-semibold rounded-lg shadow-md hover:bg-green-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-green-500 transition duration-200 disabled:bg-gray-400"
        >
          {isScanning ? 'Scanning...' : 'Fetch & Scan Recent Emails'}
        </button>
      </div>

      {error && <div className="text-center p-4 bg-red-100 text-red-700 rounded-lg">{error}</div>}

      <div className="space-y-3">
        {emails.length > 0 && emails.map(email => <EmailItem key={email.id} email={email} />)}
        {isScanning && <p className="text-center text-gray-500">Scanning your inbox...</p>}
      </div>
    </div>
  );
};

const EmailItem = ({ email }) => (
  <div className="p-4 border rounded-lg flex items-start space-x-4">
    <span
      className={`px-3 py-1 text-sm font-semibold rounded-full ${
        email.prediction === 'Spam' ? 'bg-red-200 text-red-800' : 'bg-green-200 text-green-800'
      }`}
    >
      {email.prediction}
    </span>
    <div className="flex-1">
      <p className="font-semibold text-gray-800">{email.subject}</p>
      <p className="text-sm text-gray-600 mt-1">{email.snippet}</p>
    </div>
  </div>
);

