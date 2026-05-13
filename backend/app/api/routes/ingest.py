from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
import uuid
import fitz  # PyMuPDF

from app.db.database import get_db, Document, Chunk
from app.core.chunking import semantic_chunk
from app.core.embeddings import embed_texts

router = APIRouter()


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract text from PDF or plain text files."""
    if filename.endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        return "\n\n".join(page.get_text() for page in doc)
    return file_bytes.decode("utf-8", errors="replace")


@router.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    """
    Ingest a document: extract → chunk → embed → store in pgvector.
    """
    content = await file.read()
    text = extract_text(content, file.filename)

    if not text.strip():
        raise HTTPException(400, "Could not extract text from document")

    # Store document
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        filename=file.filename,
        content=text,
        metadata_={"filename": file.filename, "size_bytes": len(content)}
    )
    db.add(doc)
    await db.flush()

    # Chunk with semantic strategy
    chunks = semantic_chunk(text, doc_metadata={"document_id": str(doc_id), "filename": file.filename})

    # Embed all chunks in one batch
    embeddings = embed_texts([c.content for c in chunks])

    # Store chunks with embeddings
    for chunk, embedding in zip(chunks, embeddings):
        embedding_str = f"[{','.join(str(x) for x in embedding)}]"
        await db.execute(text("""
            INSERT INTO chunks (id, document_id, content, embedding, chunk_index, start_char, end_char, metadata)
            VALUES (:id, :doc_id, :content, :embedding::vector, :chunk_index, :start_char, :end_char, :metadata::jsonb)
        """), {
            "id": str(uuid.uuid4()),
            "doc_id": str(doc_id),
            "content": chunk.content,
            "embedding": embedding_str,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "metadata": __import__("json").dumps(chunk.metadata)
        })

    await db.commit()

    return {
        "document_id": str(doc_id),
        "filename": file.filename,
        "chunks_created": len(chunks),
        "total_chars": len(text)
    }


@router.get("/documents")
async def list_documents(db: AsyncSession = Depends(get_db)):
    result = await db.execute(text(
        "SELECT id, filename, created_at FROM documents ORDER BY created_at DESC"
    ))
    rows = result.fetchall()
    return [{"id": str(r.id), "filename": r.filename, "created_at": r.created_at.isoformat()} for r in rows]


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str, db: AsyncSession = Depends(get_db)):
    await db.execute(text("DELETE FROM chunks WHERE document_id = :id"), {"id": document_id})
    await db.execute(text("DELETE FROM documents WHERE id = :id"), {"id": document_id})
    await db.commit()
    return {"deleted": document_id}
