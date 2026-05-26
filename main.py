from fastapi import FastAPI, Depends, UploadFile, File
from sqlalchemy.orm import Session
import shutil
import os

from database import SessionLocal, engine
from models import Base, User, Document, Role
from schemas import UserRegister, UserLogin, RoleCreate
from auth import hash_password, verify_password, create_access_token
from rag import extract_text, chunk_text, generate_embeddings

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Financial Document Management System")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/")
def home():
    return {"message": "API Running Successfully"}


@app.post("/auth/register")
def register(user: UserRegister, db: Session = Depends(get_db)):

    hashed_password = hash_password(user.password)

    db_user = User(
        name=user.name,
        email=user.email,
        password=hashed_password
    )

    db.add(db_user)
    db.commit()
    db.refresh(db_user)

    return {"message": "User Registered Successfully"}


@app.post("/auth/login")
def login(user: UserLogin, db: Session = Depends(get_db)):

    db_user = db.query(User).filter(User.email == user.email).first()

    if not db_user:
        return {"error": "User not found"}

    if not verify_password(user.password, db_user.password):
        return {"error": "Invalid Password"}

    token = create_access_token(
        {"sub": db_user.email}
    )

    return {
        "access_token": token,
        "token_type": "bearer"
    }


@app.post("/roles/create")
def create_role(role: RoleCreate, db: Session = Depends(get_db)):

    new_role = Role(role_name=role.role_name)

    db.add(new_role)
    db.commit()

    return {"message": "Role Created Successfully"}


@app.post("/documents/upload")
async def upload_document(
    title: str,
    company_name: str,
    document_type: str,
    uploaded_by: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    document = Document(
        title=title,
        company_name=company_name,
        document_type=document_type,
        file_path=file_path,
        uploaded_by=uploaded_by
    )

    db.add(document)
    db.commit()
    db.refresh(document)

    text = extract_text(file_path)

    chunks = chunk_text(text)

    embeddings = generate_embeddings(chunks)

    return {
        "message": "Document Uploaded Successfully",
        "document_id": document.id,
        "total_chunks": len(chunks)
    }


@app.get("/documents")
def get_documents(db: Session = Depends(get_db)):

    documents = db.query(Document).all()

    return documents


@app.get("/documents/{document_id}")
def get_document(document_id: int, db: Session = Depends(get_db)):

    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    return document


@app.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):

    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    db.delete(document)
    db.commit()

    return {"message": "Document Deleted Successfully"}


@app.post("/rag/search")
def semantic_search(query: str):

    query_embedding = generate_embeddings([query])[0]

    return {
        "query": query,
        "message": "Semantic Search Completed"
    }