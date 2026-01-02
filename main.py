import time
import json
import boto3
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qdrant_client import QdrantClient

# --- CONFIG ---
QDRANT_URL = "http://localhost:6333" 
COLLECTION_NAME = "nora_products_full"
BEDROCK_MODEL = "amazon.titan-embed-text-v2:0"
BASE_DIR = Path(__file__).resolve().parent

app = FastAPI()

# Allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = QdrantClient(url=QDRANT_URL)
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

class SearchQuery(BaseModel):
    query: str
    limit: int = 12

@app.post("/search")
async def search(req: SearchQuery):
    start_time = time.time()
    
    # 1. Embed Query
    body = json.dumps({"inputText": req.query, "dimensions": 1024, "normalize": True})
    resp = bedrock.invoke_model(modelId=BEDROCK_MODEL, body=body)
    vector = json.loads(resp['body'].read())['embedding']
    
    embed_time = time.time() - start_time
    
    # 2. Search Qdrant (Using the NEW Universal API)
    q_start = time.time()
    
    # FIX: Use query_points instead of search
    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=req.limit,
        with_payload=True
    )
    # query_points returns an object, so we access .points
    results = search_result.points 
    
    q_time = time.time() - q_start

    if results:
        print(f"Raw Payload: {results}")
    
    # 3. Format Response
    data = []
    for hit in results:
        p = hit.payload
        data.append({
            "id": hit.id,
            "title": p.get('title'),
            "price": p.get('price'),
            "score": hit.score,
            "image": p.get('imgUrl') or p.get('imageURL') or 'https://via.placeholder.com/300',
            "category": p.get('category'),
            "url": p.get('productURL', ""),
            "source": p.get('source', 'unknown')
        })
        
    total_time = time.time() - start_time
    
    return {
        "results": data,
        "metrics": {
            "total_time_ms": round(total_time * 1000, 2),
            "embed_time_ms": round(embed_time * 1000, 2),
            "qdrant_time_ms": round(q_time * 1000, 2)
        }
    }

# Serve index.html at root
@app.get("/")
async def serve_frontend():
    return FileResponse(BASE_DIR / "index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
