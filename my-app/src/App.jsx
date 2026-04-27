import React, { useState, useEffect, useRef } from 'react';
import './App.css'; // Assuming you'll create an App.css for styling

function App() {
  const [folderPath, setFolderPath] = useState('');
  const [files, setFiles] = useState([]);
  const [indexingMessage, setIndexingMessage] = useState('');
  const [indexingLoading, setIndexingLoading] = useState(false);

  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [ragInitialized, setRagInitialized] = useState(false);
  const [showIndexing, setShowIndexing] = useState(false);
  const messagesEndRef = useRef(null);

  const API_BASE_URL = 'http://localhost:8000'; // Your FastAPI backend URL

  useEffect(() => {
    // Check RAG system status on component mount
    const checkStatus = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/status`);
        const data = await response.json();
        setRagInitialized(data.rag_initialized);
      } catch (error) {
        console.error('Error checking RAG status:', error);
      }
    };
    checkStatus();
  }, []);

  useEffect(() => {
    // Scroll to bottom when new messages arrive
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleIndexFolder = async () => {
    setIndexingLoading(true);
    setIndexingMessage('');
    try {
      const formData = new FormData();
      if (folderPath) {
        formData.append('folder_path', folderPath);
      }
      files.forEach(file => {
        formData.append('files', file);
      });

      // Note: Indexing can take a long time. 
      // If "Failed to fetch" persists, check the Python console for errors
      // or server-side timeouts.
      const response = await fetch(`${API_BASE_URL}/index`, { 
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      if (response.ok) {
        setIndexingMessage(data.message);
        setRagInitialized(true); // RAG system should be initialized after indexing
      } else {
        setIndexingMessage(`Error: ${data.detail || 'Unknown error'}`);
      }
    } catch (error) {
      setIndexingMessage(`Network error: ${error.message}`);
      console.error('Error indexing documents:', error);
    } finally {
      setIndexingLoading(false);
    }
  };

  const handleSendMessage = async () => {
    if (!inputMessage.trim() || isLoading || !ragInitialized) return;

    const userMessage = { role: 'user', content: inputMessage };
    setMessages(prev => [...prev, userMessage]);
    setInputMessage('');
    setIsLoading(true);

    // Add loading message
    const loadingMessage = { role: 'assistant', content: 'Thinking...', isLoading: true };
    setMessages(prev => [...prev, loadingMessage]);

    try {
      const response = await fetch(`${API_BASE_URL}/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query: inputMessage }),
      });

      const data = await response.json();
      
      // Remove loading message and add actual response
      setMessages(prev => {
        const newMessages = [...prev];
        newMessages.pop(); // Remove loading message
        newMessages.push({
          role: 'assistant',
          content: data.answer,
          sources: data.sources,
          confidence: data.confidence,
          status: data.status
        });
        return newMessages;
      });
    } catch (error) {
      // Remove loading message and add error message
      setMessages(prev => {
        const newMessages = [...prev];
        newMessages.pop(); // Remove loading message
        newMessages.push({
          role: 'assistant',
          content: `Network error: ${error.message}`,
          isError: true
        });
        return newMessages;
      });
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const MessageComponent = ({ message }) => {
    const isUser = message.role === 'user';
    
    return (
      <div className={`message ${isUser ? 'user-message' : 'bot-message'}`}>
        <div className="message-content">
          <div className="message-text">
            {message.isLoading ? (
              <div className="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
              </div>
            ) : (
              message.content
            )}
          </div>
          {!isUser && !message.isLoading && (
            <div className="message-meta">
              {message.sources && (
                <div className="sources">
                  <strong>Sources:</strong>
                  <pre>{message.sources}</pre>
                </div>
              )}
              {message.confidence && (
                <div className={`confidence ${message.status === '⚠️ Low confidence' ? 'low-confidence' : ''}`}>
                  <strong>Confidence:</strong> {message.confidence} {message.status}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🤖 RAG Chatbot</h1>
        <div className="status-indicator">
          <span className={`status-dot ${ragInitialized ? 'online' : 'offline'}`}></span>
          {ragInitialized ? 'System Ready' : 'System Not Initialized'}
        </div>
      </header>

      {!ragInitialized && (
        <div className="setup-overlay">
          <div className="setup-card">
            <h2>📚 Initialize Your RAG System</h2>
            <p>Index your PDF documents to start chatting with them.</p>
            
            <div className="input-group">
              <label htmlFor="folderPath">Folder Path (optional):</label>
              <input
                type="text"
                id="folderPath"
                value={folderPath}
                onChange={(e) => setFolderPath(e.target.value)}
                placeholder="e.g., C:\MyDocs"
              />
            </div>
            
            <div className="input-group">
              <label htmlFor="fileUpload">Or Upload PDF Files:</label>
              <input
                type="file"
                id="fileUpload"
                accept=".pdf"
                multiple
                onChange={(e) => setFiles(Array.from(e.target.files))}
              />
            </div>
            
            <button 
              onClick={handleIndexFolder} 
              disabled={indexingLoading || (!folderPath && files.length === 0)}
              className="index-button"
            >
              {indexingLoading ? '⏳ Indexing...' : '🚀 Index Documents'}
            </button>
            
            {indexingMessage && (
              <div className={`message ${indexingMessage.includes('Error') ? 'error' : 'success'}`}>
                {indexingMessage}
              </div>
            )}
          </div>
        </div>
      )}

      {ragInitialized && (
        <div className="chat-container">
          <div className="messages-container">
            {messages.length === 0 ? (
              <div className="welcome-message">
                <h2>👋 Welcome to RAG Chatbot!</h2>
                <p>Ask me anything about your indexed documents.</p>
              </div>
            ) : (
              messages.map((message, index) => (
                <MessageComponent key={index} message={message} />
              ))
            )}
            <div ref={messagesEndRef} />
          </div>
          
          <div className="input-container">
            <textarea
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Ask a question about your documents..."
              rows="2"
              disabled={isLoading}
              className="message-input"
            />
            <button 
              onClick={handleSendMessage} 
              disabled={isLoading || !inputMessage.trim()}
              className="send-button"
            >
              {isLoading ? '⏳' : '📤'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
