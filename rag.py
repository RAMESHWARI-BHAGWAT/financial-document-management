from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from PyPDF2 import PdfReader

model = SentenceTransformer("all-MiniLM-L6-v2")

qdrant = QdrantClient(":memory:")

qdrant.recreate_collection(
    collection_name="financial_docs",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""

    return text


def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_text(text)


def generate_embeddings(chunks):
    return model.encode(chunks)