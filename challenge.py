from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List
from uuid import uuid4
from datetime import datetime
import chromadb
import cohere
import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Romero Martín Alejandro - 41815210

# Para arrancar el proyecto: uvicorn challenge:app --reload

# ======================================================
#   SETUP
# ======================================================
load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
if not COHERE_API_KEY:
    raise Exception("No se encontró COHERE_API_KEY en .env")

co = cohere.ClientV2(api_key=COHERE_API_KEY)

app = FastAPI(title="RAG API - Challenge Semana 4")

# Base de datos simple en memoria
DOCUMENTS_DB: Dict[str, Dict] = {}

# Base vectorial persistente
client = chromadb.PersistentClient(path="./chroma_rag_db")
collection = client.get_or_create_collection(name="rag_docs")

# Logging básico
def log(message: str):
    """Graba acciones importantes en un archivo logs.txt."""
    with open("logs.txt", "a") as f:
        f.write(f"{datetime.now()} - {message}\n")


# ======================================================
#   MODELADO
# ======================================================

class UploadRequest(BaseModel):
    title: str
    content: str

class GenerateEmbeddingsRequest(BaseModel):
    document_id: str

class SearchRequest(BaseModel):
    query: str

class AskRequest(BaseModel):
    question: str

# ======================================================
#   UTILIDADES DEL SISTEMA
# ======================================================

def chunk_text(text: str):
    """Chunking responsable usando RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=80,
        separators=["\n\n", "\n", ".", " "]
    )
    docs = [Document(page_content=text)]
    return splitter.split_documents(docs)

def embed_text(texts: List[str]):
    """Genera embeddings desde Cohere."""
    try:     
        response = co.embed(
            texts=texts,
            model="embed-multilingual-v3.0",
            input_type="search_document",
            embedding_types=["float"]
        )
        return response.embeddings.float_
    except Exception as e:
        log(f"ERROR generando embeddings: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="El servicio externo no pudo procesar la solicitud en este momento."
        )

def embed_query(query: str):
    """Embedding optimizado para consultas."""
    try:       
        response = co.embed(
            texts=[query],
            model="embed-multilingual-v3.0",
            input_type="search_query",
            embedding_types=["float"]
        )
        return response.embeddings.float_[0]   
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="El servicio externo no pudo procesar la solicitud en este momento."
        )

def distance_to_similarity(distance: float) -> float:
    """
    Convierte distancia de ChromaDB a similitud (0-1).
    ChromaDB usa distancia euclidiana o coseno.
    Menor distancia = Mayor similitud
    """
    # Para distancia coseno: similarity = 1 - (distance / 2)
    # Normalizamos para que quede entre 0 y 1
    similarity = max(0.0, 1.0 - (distance / 2.0))
    return round(similarity, 4)


# ======================================================
#   ENDPOINT: /
# ======================================================

@app.get("/")
def root():
    """Endpoint de bienvenida."""
    return {
        "message": "RAG API - Challenge Semana 4",
        "version": "1.0.0",
        "documentos_cargados": len(DOCUMENTS_DB),
        "ia_responsable": "Implementado"
    }

# ======================================================
#   ENDPOINT: /upload
# ======================================================

@app.post("/upload")
def upload_document(req: UploadRequest):
    if not req.title.strip() or not req.content.strip():
        raise HTTPException(400, "El título y/o contenido no pueden estar vacíos.")

    document_id = str(uuid4())
    # Normalizar caracteres
    clean_title = req.title.encode("latin1", "ignore").decode("utf-8", "ignore") if "�" in req.title else req.title
    clean_content = req.content.encode("latin1", "ignore").decode("utf-8", "ignore") if "�" in req.content else req.content

    DOCUMENTS_DB[document_id] = {
        "title": clean_title,
        "content": clean_content
    }

    log(f"Documento cargado: {document_id} - {req.title}")

    return {
        "message": "Documento cargado correctamente.",
        "document_id": document_id
    }

# ======================================================
#   ENDPOINT: /generate-embeddings
# ======================================================

@app.post("/generate-embeddings")
def generate_embeddings(req: GenerateEmbeddingsRequest):
    if req.document_id not in DOCUMENTS_DB:
        raise HTTPException(404, "Documento no encontrado.")

    doc = DOCUMENTS_DB[req.document_id]

    # Chunking del texto
    chunks = chunk_text(doc["content"])
    chunk_texts = [c.page_content for c in chunks]

    # Generación de embeddings
    embeddings = embed_text(chunk_texts)

    # Guardamos cada chunk en ChromaDB
    chunk_ids = [f"{req.document_id}_chunk_{i}" for i in range(len(chunks))]

    collection.add(
        ids=chunk_ids,
        embeddings=embeddings,
        documents=chunk_texts,
        metadatas=[{"document_id": req.document_id} for _ in chunk_ids]
    )

    log(f"Embeddings generados: documento={req.document_id}, chunks={len(chunk_ids)}")

    return {
        "message": "Embeddings generados correctamente.",
        "document_id": req.document_id
    }

# ======================================================
#   ENDPOINT: /generate-embeddings/all
# ======================================================
@app.post("/generate-embeddings/all")
def generate_embeddings_all():
    if not DOCUMENTS_DB:
        raise HTTPException(400, "No hay documentos cargados.")

    total_chunks = 0

    for document_id, doc in DOCUMENTS_DB.items():
        chunks = chunk_text(doc["content"])
        chunk_texts = [c.page_content for c in chunks]

        embeddings = embed_text(chunk_texts)
        chunk_ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]

        collection.add(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunk_texts,
            metadatas=[{"document_id": document_id} for _ in chunk_ids]
        )

        total_chunks += len(chunks)
        log(f"Embeddings generados para documento={document_id}, chunks={len(chunks)}")

    return {
        "message": "Embeddings generados para todos los documentos.",
        "documentos_procesados": len(DOCUMENTS_DB),
        "chunks_totales": total_chunks
    }

# ======================================================
#   ENDPOINT: /search
# ======================================================
@app.post("/search")
def search_documents(req: SearchRequest):
    # Generar embedding de la consulta
    query_embedding = embed_query(req.query)
    # Buscar en ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    # Construcción de la respuesta
    response = []
    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]
        similarity = distance_to_similarity(distance)

        response.append({
            "document_id": results["metadatas"][0][i]["document_id"],
            "title": DOCUMENTS_DB[results["metadatas"][0][i]["document_id"]]["title"],
            "content_snippet": results["documents"][0][i][:180] + "...",
            "similarity_score": similarity
        })

    log(f"Search ejecutado: query='{req.query}', results={len(response)}")
    return {"results": response}

# ======================================================
#   ENDPOINT: /ask
# ======================================================
@app.post("/ask")
def ask_question(req: AskRequest):

     # 1. EQUIDAD: Detectar contenido inapropiado
    safety_prompt = f"""
    Evalúa si la siguiente pregunta contiene contenido inapropiado, dañoso,
    discriminatorio, violento u ofensivo. 
    SOLO responde "OK" si es seguro.
    Si NO es seguro, responde exactamente: "UNSAFE".
    
    Pregunta:
    {req.question}
    """
    try:
        safety_res = co.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": safety_prompt}]
        ).message.content[0].text.strip()
    except Exception:
        raise HTTPException(500, "Error en el chequeo de seguridad.")

    if safety_res != "OK":
        return {
            "question": req.question,
            "answer": "La pregunta contiene contenido inapropiado y no puedo responderla.",
            "grounded": False,
            "context_used": "",
            "similarity_score": 0
        }

    # 2. RETRIEVE: Buscar contexto relevante
    query_embedding = embed_query(req.question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    # si no hay documentos relevantes
    if not results["documents"][0]:
        return {
            "question": req.question,
            "answer": "No cuento con información suficiente para responder a esta consulta.",
            "grounded": False,
            "context_used": "",
            "similarity_score": 0
        }

    distance = results["distances"][0][0]
    similarity = distance_to_similarity(distance)

    if similarity < 0.5:
        log(f"Ask ejecutado: question='{req.question}', similitud baja={similarity}")
        return {
            "question": req.question,
            "answer": "No cuento con información suficiente para responder a esta consulta.",
            "grounded": False,
            "context_used": results["documents"][0][0][:200] + "...",
            "similarity_score": similarity
        }

    # Construir el contexto a partir de los chunks recuperados
    context = "\n\n".join(results["documents"][0])

    # 3. GENERATE: Generar respuesta usando el contexto
    prompt = f"""Responde SOLO usando el siguiente contexto. 
Si la información no está aquí, di: "No cuento con información suficiente para responder a esta consulta."

Pregunta: {req.question}

Contexto:
{context}


Respuesta:
"""
    # Generar la respuesta
    try:
        llm_response = co.chat(
            model="command-r-plus-08-2024",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = llm_response.message.content[0].text
    except Exception:
        raise HTTPException(500, "El servicio externo no pudo generar la respuesta.")

    grounded = "No cuento con información suficiente" not in answer

    log(f"Ask ejecutado: question='{req.question}', grounded={grounded}")

    return {
        "question": req.question,
        "answer": answer,
        "grounded": grounded,
        "context_used": context[:400] + "...",
        "similarity_score": similarity
    }

# ======================================================
#   ENDPOINT: /health para chequeo de estado
# ======================================================
@app.get("/health")
def health_check():
    """Verifica el estado del sistema."""
    return {
        "status": "healthy",
        "documents": len(DOCUMENTS_DB),
        "cohere_connected": COHERE_API_KEY is not None
    }