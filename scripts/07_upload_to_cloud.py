# scripts/07_upload_points_to_cloud.py
import sys
import os
import pandas as pd
import json
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')));

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# --- CONFIG ---
CLOUD_URL = os.getenv('QDRANT_CLOUD_URL')
API_KEY = os.getenv('QDRANT_API_KEY')
COLLECTION_NAME = "nora_cloud_test"

INPUT_CSV = "data/raw/amazon_products_10k.csv"
LOCAL_OUTPUT_FILE = "data/batch/10k_output_titan.jsonl.out"

def main():
    print(f"Connecting to Qdrant Cloud...")
    # FIX: Set timeout=60 to prevent ReadTimeout during upload
    client = QdrantClient(url=CLOUD_URL, api_key=API_KEY, timeout=60)
    
    # 1. Load Embeddings
    embeddings_map = {}
    print(f"Reading {LOCAL_OUTPUT_FILE}...")
    with open(LOCAL_OUTPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            if "modelOutput" in data and "embedding" in data["modelOutput"]:
                embeddings_map[data['recordId']] = data["modelOutput"]["embedding"]
                
    print(f"Loaded {len(embeddings_map)} embeddings.")
    
    # 2. Recreate Cloud Collection
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
    )
    
    # 3. Load Data & Upsert
    df = pd.read_csv(INPUT_CSV)
    batch_points = []
    total_uploaded = 0
    
    for idx, row in df.iterrows():
        str_id = str(idx)
        if str_id in embeddings_map:
            try:
                payload = {
                    "asin": str(row['asin']),
                    "title": str(row['title']),
                    "price": float(row['price']) if pd.notna(row['price']) else 0.0,
                    "imgUrl": str(row['imgUrl']),
                    "productURL": str(row['productURL']),
                    "category_id": int(row['category_id']),
                    "stars": float(row['stars']) if pd.notna(row['stars']) else 0.0,
                    "reviews": int(row['reviews']) if pd.notna(row['reviews']) else 0
                }
                
                batch_points.append(PointStruct(
                    id=int(idx),
                    vector=embeddings_map[str_id],
                    payload=payload
                ))
            except Exception:
                pass
        
        # FIX: Reduced batch size to 250 to ensure reliable upload over internet
        if len(batch_points) >= 250:
            try:
                client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
                total_uploaded += len(batch_points)
                print(f"Upserted {total_uploaded} items...")
            except Exception as e:
                print(f"Batch failed: {e}")
            batch_points = []
            
    if batch_points:
        client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
        total_uploaded += len(batch_points)
        
    print(f"✅ Uploaded {total_uploaded} items to Cloud!")

if __name__ == "__main__":
    main()
