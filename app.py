import os
import re
import time
import glob
from typing import List, Optional
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder # type: ignore
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil # For handling file uploads

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

@asynccontextmanager
async def lifespan(app: FastAPI):
    global embeddings, reranker
    print("Loading embeddings and reranker models...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    print("Models loaded.")
    yield

app = FastAPI(lifespan=lifespan)

# CORS middleware to allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to store RAG components
vectorstore = None
bm25 = None
chunks = []
reranker = None
embeddings = None

def clean_text(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()

def load_pdfs(pdf_paths: List[str]):
    all_docs = []
    for path in pdf_paths:
        if not os.path.exists(path):
            print(f"Warning: {path} not found")
            continue
        loader = PyPDFLoader(path)
        docs = loader.load()
        for i, doc in enumerate(docs):
            # Always store only the basename to avoid duplicate source paths
            doc.metadata["source"] = os.path.basename(path)
            doc.metadata["page"] = i + 1
            doc.page_content = clean_text(doc.page_content)
        all_docs.extend(docs)
        print(f"Loaded {len(docs)} pages from {os.path.basename(path)}")
    return all_docs

def summarize_single_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    full_text = "\n".join(doc.page_content for doc in docs)
    full_text = clean_text(full_text)
    if len(full_text) > 4000:
        full_text = full_text[:4000]
    prompt = f"Summarise the following document in 5-7 sentences:\n\n{full_text}\n\nSummary:"
    resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=500
    )
    return resp.choices[0].message.content

def build_bm25_index(chunks_list): # Renamed to avoid conflict with global bm25
    tokenized = [re.findall(r'\b[a-z0-9]+\b', c.page_content.lower()) for c in chunks_list]
    return BM25Okapi(tokenized)

def bm25_search(bm25_index, query, chunks_list, k=30): # Renamed
    tokens = re.findall(r'\b[a-z0-9]+\b', query.lower())
    scores = bm25_index.get_scores(tokens)
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [(chunks_list[i], scores[i]) for i in top if scores[i] > 0]

def retrieve_with_rerank(vectorstore_instance, bm25_instance, chunks_list, query, reranker_instance, k_dense=100, k_lexical=50): # Renamed
    # Dense retrieval
    dense_results = vectorstore_instance.similarity_search_with_score(query, k=k_dense)
    dense_docs = [doc for doc, _ in dense_results]
    dense_distances = [score for _, score in dense_results]  # L2 distances, lower = better

    # Lexical retrieval
    lexical_results = bm25_search(bm25_instance, query, chunks_list, k=k_lexical)
    lexical_docs = [doc for doc, _ in lexical_results]
    lexical_scores = [score for _, score in lexical_results]
    if lexical_scores:
        max_ls = max(lexical_scores)
        lexical_scores = [s / max_ls for s in lexical_scores]

    # Combine unique docs
    doc_map = {}
    for doc, dist in zip(dense_docs, dense_distances):
        doc_map[doc.page_content] = (doc, -dist)
    for doc, lscore in zip(lexical_docs, lexical_scores):
        if doc.page_content not in doc_map:
            doc_map[doc.page_content] = (doc, lscore)

    all_docs = list(doc_map.keys())
    if not all_docs:
        return [], [], 0.0

    candidate_docs = [doc_map[k][0] for k in all_docs[:100]]

    # Rerank
    pairs = [[query, doc.page_content] for doc in candidate_docs] # type: ignore
    rerank_scores = reranker_instance.predict(pairs)
    reranked = sorted(zip(candidate_docs, rerank_scores), key=lambda x: x[1], reverse=True)
    reranked_docs = [doc for doc, _ in reranked]
    reranked_scores = [score for _, score in reranked]

    # Fix confidence: convert L2 distances to similarities properly
    # Chroma with cosine space returns distances where 0=identical, 2=opposite
    if dense_distances:
        top3_distances = sorted(dense_distances)[:3]
        # Convert L2 distance to cosine similarity: sim = 1 - (d^2 / 2)
        top3_similarities = [max(0.0, 1.0 - (d * d / 2.0)) for d in top3_distances]
        confidence = float(np.mean(top3_similarities))
    else:
        confidence = 0.0

    return reranked_docs, reranked_scores, confidence

def expand_query(query: str) -> str:
    """
    Fix typos, expand abbreviations, and make the query more searchable.
    Uses LLM to clean and enrich the query before retrieval.
    """
    prompt = f"""You are a query preprocessor. Do the following to the user query:
1. Fix any spelling mistakes or typos
2. Expand abbreviations if they are common technical terms (e.g. "SVM" → "Support Vector Machine SVM")
3. Rewrite to be more specific and include synonyms

Output ONLY the rewritten query. No explanation.

Original query: {query}
Rewritten query:"""
    try:
        resp = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=150
        )
        expanded = resp.choices[0].message.content.strip()
        # Strip quotes if LLM wraps in them
        expanded = expanded.strip('"').strip("'")
        if expanded and len(expanded) > 3:
            return expanded
    except Exception: # type: ignore
        pass
    return query

def ask_question(vectorstore_instance, bm25_instance, chunks_list, reranker_instance, query, debug=False, threshold=0.25): # Renamed
    # Expand / fix the query via LLM (handles typos + acronyms)
    expanded = expand_query(query)
    if debug and expanded != query:
        print(f"[EXPANDED] {expanded}")

    retrieved_docs, rerank_scores, confidence = retrieve_with_rerank( # type: ignore
        vectorstore_instance, bm25_instance, chunks_list, expanded, reranker_instance
    )

    if not retrieved_docs:
        return "No relevant documents found. Please try a different question."

    if debug:
        print(f"[DEBUG] Retrieved {len(retrieved_docs)} chunks, confidence = {confidence:.3f}")
        print(f"[DEBUG] Top rerank score = {rerank_scores[0]:.3f}" if rerank_scores else "")

    # Build context from top 10 reranked chunks
    context_parts = []
    for doc in retrieved_docs[:10]:
        src = doc.metadata.get("source", "unknown") # type: ignore
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[Source: {src}, page {page}]\n{doc.page_content}")
    context = "\n\n".join(context_parts)
    if len(context) > 12000:
        context = context[:12000]

    prompt = f"""You are a precise assistant that answers questions ONLY using the provided PDF context.

Rules:
- Answer ONLY from the context below. Do not use any external knowledge.
- If the question asks what an acronym or abbreviation stands for, look for it in the context and answer directly.
- If the answer is a list, enumerate the items clearly.
- If you cannot find the answer in the context, say exactly: "I cannot find that information in the provided PDFs."
- Cite the source file and page number where you found the answer.

Context:
{context}

Question: {query}

Answer:"""

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=800
            )
            answer = resp.choices[0].message.content

            source_summary = "\n".join(set(
                f"- {doc.metadata.get('source')} (page {doc.metadata.get('page')})" # type: ignore
                for doc in retrieved_docs[:5]
            ))
            status = "⚠️ Low confidence" if confidence < threshold else "✓"
            return {
                "answer": answer,
                "sources": source_summary,
                "confidence": f"{confidence:.2%}",
                "status": status
            }
        except Exception as e:
            if attempt == 2:
                raise HTTPException(status_code=500, detail=f"LLM API error: {e}")
            time.sleep(2 ** attempt)

    raise HTTPException(status_code=500, detail="LLM connection error.")

def get_or_create_vectorstore(chunks_list, embeddings_instance, persist_dir="./chroma_db"):
    global vectorstore
    # 1. Properly close existing connection to release file locks (Crucial for Windows)
    if vectorstore is not None:
        vectorstore = None
    
    # 2. Delete old DB if it exists
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir, ignore_errors=True)
        
    print(f"Creating new vector store at {persist_dir}")
    return Chroma.from_documents(chunks_list, embeddings_instance, persist_directory=persist_dir)

# --- FastAPI Endpoints ---

@app.post("/index")
async def index_documents(folder_path: Optional[str] = Form(None), files: List[UploadFile] = File(None)):
    global vectorstore, bm25, chunks, embeddings, reranker

    pdf_files = []
    temp_dir = "temp_uploaded_pdfs"
    os.makedirs(temp_dir, exist_ok=True)

    if folder_path:
        if os.path.isdir(folder_path):
            pdf_files.extend(glob.glob(os.path.join(folder_path, "**", "*.pdf"), recursive=True))
        else:
            raise HTTPException(status_code=400, detail=f"Folder path '{folder_path}' not found.")

    if files:
        for file in files:
            if file.filename.endswith(".pdf"):
                file_path = os.path.join(temp_dir, file.filename)
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(file.file, buffer)
                pdf_files.append(file_path)
            else:
                print(f"Skipping non-PDF file: {file.filename}")

    if not pdf_files:
        raise HTTPException(status_code=400, detail="No PDF files provided for indexing.")

    print(f"\nLoading {len(pdf_files)} PDF(s)...")
    docs = load_pdfs(pdf_files)
    print(f"Total loaded pages: {len(docs)}")

    print("\n🔄 Chunking documents...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=150)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    print("Building embeddings & vector store...")
    vectorstore = get_or_create_vectorstore(chunks, embeddings, "./chroma_db") # type: ignore

    print("Building BM25 lexical index...")
    bm25 = build_bm25_index(chunks)

    # Clean up temporary uploaded files
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    return {"message": f"Successfully indexed {len(pdf_files)} PDF(s) and created {len(chunks)} chunks."}

class QuestionRequest(BaseModel):
    query: str
    debug: bool = False
    threshold: float = 0.25

class AnswerResponse(BaseModel):
    answer: str
    sources: str
    confidence: str
    status: str

@app.post("/ask", response_model=AnswerResponse)
async def ask_question_endpoint(request: QuestionRequest):
    global vectorstore, bm25, chunks, reranker

    if vectorstore is None or bm25 is None or not chunks or reranker is None:
        raise HTTPException(status_code=400, detail="RAG system not initialized. Please index documents first.")

    try:
        result = ask_question(vectorstore, bm25, chunks, reranker, request.query, request.debug, request.threshold) # type: ignore
        return result
    except HTTPException as e:
        raise e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

@app.get("/status")
async def get_status():
    return {
        "rag_initialized": vectorstore is not None and bm25 is not None and bool(chunks) and reranker is not None,
        "num_chunks": len(chunks) if chunks else 0
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)