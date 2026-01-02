# scripts/11_harvest_async.py
import sys
import os
import pandas as pd
import json
import boto3
import time
import queue
import threading
from qdrant_client.models import PointStruct, VectorParams, Distance
from dotenv import load_dotenv
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.database.qdrant_client import ProductVectorDB
load_dotenv()  # Load .env file

AWS_ACCOUNT_ID = os.getenv('AWS_ACCOUNT_ID')
# CONFIG
BUCKET_NAME = f"bedrock-batch-{AWS_ACCOUNT_ID}-us-east-1"
REGION = "us-east-1"
COLLECTION_NAME = "nora_products_full"
INPUT_CSV = "data/raw/amazon_products.csv"
DOWNLOAD_DIR = "data/harvest"

# Thread-safe Queue
file_queue = queue.Queue(maxsize=2) # Only buffer 2 files (4GB) to save RAM/Disk

def downloader_thread(s3_keys, stop_event):
    s3 = boto3.client('s3', region_name=REGION)
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    for key in s3_keys:
        if stop_event.is_set(): break

        if key.endswith("manifest.json.out"):
            continue

        local_file = f"{DOWNLOAD_DIR}/{os.path.basename(key)}"
        
        if not os.path.exists(local_file):
            print(f"[Downloader] Downloading {key}...")
            s3.download_file(BUCKET_NAME, key, local_file)
        else:
            print(f"[Downloader] Found existing {local_file}")
            
        file_queue.put(local_file) # Block if queue full
        
    file_queue.put(None) # Signal done

def main():
    print("--- ASYNC HARVEST PIPELINE ---")
    s3 = boto3.client('s3', region_name=REGION)
    db = ProductVectorDB()
    
    # 1. List Files
    print("Listing S3 files...")
    paginator = s3.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=BUCKET_NAME, Prefix="full-run/output/")
    s3_keys = [obj['Key'] for page in pages for obj in page.get('Contents', []) if obj['Key'].endswith('.out')]
    print(f"Found {len(s3_keys)} files.")
    
    # 2. Load CSV (Fast Lookup)
    print("Loading CSV...")
    df = pd.read_csv(INPUT_CSV, usecols=['asin', 'title', 'price', 'imgUrl', 'productURL', 'category_id', 'stars', 'reviews'])

    print(f"Resetting collection '{COLLECTION_NAME}'...")
    if db.client.collection_exists(COLLECTION_NAME):
        db.client.delete_collection(COLLECTION_NAME)
        
    # Re-create with clean config
    db.client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        # Optional: Disable indexing during load for speed, then re-enable later
        # optimizers_config={"indexing_threshold": 0} 
    )
    print("✅ Collection reset.")
    
    # 3. Start Downloader
    stop_event = threading.Event()
    t = threading.Thread(target=downloader_thread, args=(s3_keys, stop_event))
    t.start()
    
    # 4. Process Loop (Consumer)
    while True:
        local_file = file_queue.get()
        if local_file is None: break
        
        print(f"[Processor] Processing {local_file}...")
        try:
            embeddings = {}
            with open(local_file, 'r', encoding='utf-8') as f:
                for line in f:
                    d = json.loads(line)
                    if "modelOutput" in d:
                        embeddings[int(d['recordId'])] = d["modelOutput"]["embedding"]
            
            print(f"[Processor] Loaded {len(embeddings)} vectors. Upserting...")
            
            batch_points = []
            for rid, vec in embeddings.items():
                if 0 <= rid < len(df):
                    try:
                        row = df.iloc[rid]
                        # ... (Same payload construction) ...
                        payload = {
                            "asin": str(row['asin']),
                            "title": str(row['title']),
                            "price": float(row['price']) if pd.notna(row['price']) else 0.0,
                            "imgUrl": str(row['imgUrl']),
                            "productURL": str(row['productURL']),
                            "category_id": int(row['category_id']) if pd.notna(row['category_id']) else 0,
                            "stars": float(row['stars']) if pd.notna(row['stars']) else 0.0,
                            "reviews": int(row['reviews']) if pd.notna(row['reviews']) else 0
                        }
                        batch_points.append(PointStruct(id=rid, vector=vec, payload=payload))
                    except: pass
                
                if len(batch_points) >= 1200:
                    db.client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
                    batch_points = []
            
            if batch_points:
                db.client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
            
            print(f"[Processor] Done. Deleting {local_file}")
            os.remove(local_file)
            
        except Exception as e:
            print(f"Error processing {local_file}: {e}")
            
    print("HARVEST COMPLETE.")
    t.join()

if __name__ == "__main__":
    main()
