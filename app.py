from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from typing import List, Optional
import os, tempfile, requests, time, logging, asyncio
import hashlib
from urllib.parse import urlparse
from langchain_openai import OpenAIEmbeddings


from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate

from dotenv import load_dotenv

load_dotenv()
# ========== Setup ==========
app = FastAPI(title="HackRx LLM RAG API", version="2.2")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Set environment variables
# os.environ["GOOGLE_API_KEY"] = "KEY"   # Replace with your real Google API key
# os.environ["OPENAI_API_KEY"] = "KEY"   # Replace with your real OpenAI API key

for var in ["GOOGLE_API_KEY", "OPENAI_API_KEY"]:
    if not os.getenv(var):
        raise ValueError(f"{var} missing in .env")
logging.info("Env vars loaded")

# ========== Request Model ==========
class QARequest(BaseModel):
    documents: str  # Single document URL
    questions: List[str]

# ========== Prompt ==========
prompt_template = PromptTemplate(
    template="""
You are an assistant answering questions based only on the given policy document.

Instructions:
- Extract the answer in **simple, reader-friendly language**.
- Avoid legal jargon, long clauses, or policy references.
- If the answer is not found, return exactly: "Information not available."
- Keep answers short and precise (1–2 sentences max).
- Do NOT copy entire policy sections or bullet points.

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)

# ========== Helpers ==========
def get_faiss_folder(doc_hash: str) -> str:
    folder = os.path.join("faiss_indexes", doc_hash)
    os.makedirs(folder, exist_ok=True)
    return folder

def faiss_index_exists(folder: str) -> bool:
    return os.path.exists(os.path.join(folder, "index.faiss")) and \
           os.path.exists(os.path.join(folder, "index.pkl"))

def download_and_hash_document(url: str, ext: str) -> (str, str):
    response = requests.get(url)
    content = response.content

    # Compute SHA-256 hash
    doc_hash = hashlib.sha256(content).hexdigest()

    # Save to temp file
    temp_path = os.path.join(tempfile.gettempdir(), f"document.{ext}")
    with open(temp_path, 'wb') as f:
        f.write(content)

    return temp_path, doc_hash

def load_document(file_path: str, ext: str):
    loader = {
        "pdf": PyPDFLoader,
        "txt": lambda p: TextLoader(p, encoding="utf-8"),
        "docx": Docx2txtLoader
    }.get(ext.lower())

    if not loader:
        raise ValueError(f"Unsupported file extension: .{ext}")

    return loader(file_path).load()

def split_document(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50)
    return splitter.split_documents(docs)

# ========== FAISS Logic ==========
def load_or_build_faiss_index(chunks, doc_hash):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    folder = get_faiss_folder(doc_hash)

    if faiss_index_exists(folder):
        logging.info(f"Using cached FAISS index for hash '{doc_hash}'")
        return FAISS.load_local(folder, embeddings, allow_dangerous_deserialization=True)
    else:
        logging.info(f"No FAISS index for hash '{doc_hash}', building new one...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(folder)
        return vectorstore

# ========== Chain Setup ==========
def build_qa_chain(vectorstore):
    retriever = vectorstore.as_retriever()
    llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.3)
    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=False,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt_template}
    )

# ========== Async Q&A ==========
async def answer_questions_async(chain, questions):
    async def ask(q):
        return await asyncio.to_thread(chain.invoke, {"query": q})
    results = await asyncio.gather(*[ask(q) for q in questions])
    return [r["result"] for r in results]

# ========== API Endpoint ==========
@app.post("/hackrx/run")
async def run_hackrx_rag(req: QARequest, authorization: Optional[str] = Header(None)):
    try:
        total_start = time.time()
        stage_time = lambda: f"{time.time() - total_start:.2f}s"

        # 1. Authorization
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Unauthorized: Missing or invalid Bearer token")
        logging.info(f"[{stage_time()}] Authorization passed.")

        # 2. File extension and hash
        ext = req.documents.split('.')[-1].split('?')[0]
        logging.info(f"[{stage_time()}] Extracted file extension: .{ext}")

        file_path, doc_hash = download_and_hash_document(req.documents, ext)
        logging.info(f"[{stage_time()}] Document downloaded and hashed: {doc_hash[:8]}...")

        faiss_folder = get_faiss_folder(doc_hash)
        logging.info(f"[{stage_time()}] FAISS folder resolved: {faiss_folder}")

        # 3. Vectorstore logic
        if faiss_index_exists(faiss_folder):
            logging.info(f"[{stage_time()}] FAISS index found, loading from cache")
            vectorstore = load_or_build_faiss_index(None, doc_hash)
        else:
            logging.info(f"[{stage_time()}] FAISS index not found, processing document...")
            docs = load_document(file_path, ext)
            logging.info(f"[{stage_time()}] Document loaded with {len(docs)} pages/chunks (pre-split)")
            chunks = split_document(docs)
            logging.info(f"[{stage_time()}] Document split into {len(chunks)} chunks")
            vectorstore = load_or_build_faiss_index(chunks, doc_hash)
            logging.info(f"[{stage_time()}] FAISS index built and saved")

        # 4. QA chain and inference
        chain = build_qa_chain(vectorstore)
        logging.info(f"[{stage_time()}] QA chain constructed, starting question answering")

        answers = await answer_questions_async(chain, req.questions)
        logging.info(f"[{stage_time()}] Answered {len(req.questions)} questions")

        total_elapsed = time.time() - total_start
        logging.info(f"[{stage_time()}] Total processing completed in {total_elapsed:.2f}s")

        return {"answers": answers}

    except Exception as e:
        logging.exception(f"[{stage_time()}] Error during /hackrx/run")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
