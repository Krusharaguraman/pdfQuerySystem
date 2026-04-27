# 🤖 RAG Chatbot

A modern AI-powered chatbot that allows you to chat with your PDF documents using Retrieval-Augmented Generation (RAG) technology.

## ✨ Features

- **📚 Document Indexing**: Index multiple PDF files from folders or uploads
- **💬 Natural Chat Interface**: Modern chatbot UI with message history
- **🔍 Smart Retrieval**: Combines dense vector search and BM25 lexical search
- **🎯 Reranking**: Uses cross-encoder for improved answer relevance
- **📊 Confidence Scoring**: Shows confidence levels for each answer
- **🔗 Source Citations**: Provides exact PDF and page references
- **⚡ Real-time Responses**: Typing indicators and smooth animations
- **🎨 Modern UI**: Beautiful gradient-based design with responsive layout

## 🏗️ Architecture

### Backend (FastAPI + Python)
- **FastAPI**: Modern web framework for the API
- **LangChain**: Document processing and text splitting
- **ChromaDB**: Vector database for embeddings
- **BM25**: Lexical search for keyword matching
- **Cross-Encoder**: Reranking for better relevance
- **Groq**: LLM API for responses
- **HuggingFace**: Embedding models

### Frontend (React + Vite)
- **React 19**: Modern React with hooks
- **Vite**: Fast build tool and dev server
- **CSS3**: Custom styling with animations
- **Responsive Design**: Works on desktop and mobile

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- Groq API key

### Backend Setup

1. **Clone and navigate to project**:
```bash
cd RAGChatbot
```

2. **Create virtual environment**:
```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
```bash
# Create .env file with your Groq API key
GROQ_API_KEY="your_groq_api_key_here"
```

5. **Start the backend server**:
```bash
python app.py
```

The backend will start on `http://localhost:8000`

### Frontend Setup

1. **Navigate to frontend directory**:
```bash
cd my-app
```

2. **Install dependencies**:
```bash
npm install
```

3. **Start the development server**:
```bash
npm run dev
```

The frontend will start on `http://localhost:5173`

## 📖 Usage

1. **Index Documents**:
   - Upload PDF files or provide a folder path
   - Wait for indexing to complete
   - System will show "System Ready" status

2. **Start Chatting**:
   - Type questions about your documents
   - Get answers with source citations
   - View confidence scores for each response

3. **Features**:
   - **Enter to Send**: Press Enter to send messages
   - **Message History**: Scroll through full conversation
   - **Source Tracking**: See exactly where answers come from
   - **Confidence Indicators**: Green ✓ for high confidence, orange ⚠️ for low

## 🔧 Configuration

### Environment Variables
```bash
GROQ_API_KEY=your_api_key_here
```

### Backend Settings
- **Port**: 8000 (configurable in `app.py`)
- **Host**: 0.0.0.0 (accessible from any network)
- **Chunk Size**: 600 characters with 150 overlap
- **Max Retrieval**: 100 dense + 50 lexical results

### Frontend Settings
- **API URL**: `http://localhost:8000` (change in `App.jsx`)
- **CORS**: Configured for localhost:5173

## 📁 Project Structure

```
RAGChatbot/
├── app.py                 # FastAPI backend
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables
├── chroma_db/            # Vector database storage
├── my-app/               # React frontend
│   ├── src/
│   │   ├── App.jsx       # Main React component
│   │   └── App.css       # Styling
│   ├── package.json      # Node.js dependencies
│   └── vite.config.js    # Vite configuration
└── README.md             # This file
```

## 🔍 API Endpoints

### `POST /index`
Index PDF documents for searching.

**Parameters:**
- `folder_path` (optional): Path to folder containing PDFs
- `files` (optional): List of PDF files to upload

**Response:**
```json
{
  "message": "Successfully indexed 3 PDF(s) and created 150 chunks."
}
```

### `POST /ask`
Ask a question about indexed documents.

**Parameters:**
```json
{
  "query": "What is the main objective?",
  "debug": false,
  "threshold": 0.25
}
```

**Response:**
```json
{
  "answer": "The main objective is...",
  "sources": "- 1.pdf (page 1)\n- 2.pdf (page 5)",
  "confidence": "85.30%",
  "status": "✓"
}
```

### `GET /status`
Check system initialization status.

**Response:**
```json
{
  "rag_initialized": true,
  "num_chunks": 150
}
```

## 🎯 How It Works

1. **Document Processing**:
   - PDFs are loaded and text extracted
   - Text is cleaned and split into chunks
   - Chunks are stored with metadata (source, page)

2. **Indexing**:
   - Dense embeddings created for each chunk
   - BM25 index built for lexical search
   - Stored in ChromaDB vector database

3. **Query Processing**:
   - User query is expanded/fixed by LLM
   - Dense search finds similar chunks
   - BM25 search finds keyword matches
   - Results are combined and reranked

4. **Response Generation**:
   - Top chunks used as context
   - LLM generates answer from context only
   - Sources and confidence calculated
   - Response returned with citations

## 🛠️ Dependencies

### Python Backend
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `groq` - LLM API client
- `langchain-community` - Document processing
- `langchain-text-splitters` - Text chunking
- `langchain-huggingface` - Embeddings
- `chromadb` - Vector database
- `rank-bm25` - Lexical search
- `sentence-transformers` - Reranking
- `python-multipart` - File uploads
- `python-dotenv` - Environment variables
- `numpy` - Numerical operations

### Node.js Frontend
- `react` - UI framework
- `react-dom` - DOM rendering
- `vite` - Build tool

## 🔒 Security Notes

- Keep your `.env` file secure and never commit it to version control
- API keys should be stored securely
- The CORS settings are configured for localhost only

## 🐛 Troubleshooting

### Common Issues

1. **Backend won't start**:
   - Check Python version (3.8+)
   - Verify all dependencies installed
   - Check Groq API key in `.env`

2. **Frontend can't connect**:
   - Ensure backend is running on port 8000
   - Check CORS settings in `app.py`
   - Verify API URL in `App.jsx`

3. **Low confidence answers**:
   - Try rephrasing questions
   - Check if documents are properly indexed
   - Verify PDF content is readable

4. **File upload issues**:
   - Ensure files are PDF format
   - Check file size limits
   - Verify temporary directory permissions

## 🚀 Future Enhancements

- [ ] Support for more document formats (DOCX, TXT)
- [ ] User authentication and session management
- [ ] Document management (delete/reindex individual files)
- [ ] Advanced search filters
- [ ] Export conversation history
- [ ] Multiple chatbot personalities
- [ ] Real-time collaboration
- [ ] Cloud deployment options

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

If you encounter any issues or have questions, please open an issue on the repository.

---

**Built with ❤️ using FastAPI, React, and modern AI technologies**
