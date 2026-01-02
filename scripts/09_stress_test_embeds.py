# scripts/11_harvest_stress_test.py
import sys
import os
import pandas as pd
import json
import boto3
import time
from qdrant_client.models import PointStruct, VectorParams, Distance
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.database.qdrant_client import ProductVectorDB
load_dotenv()  # Load .env file

AWS_ACCOUNT_ID = os.getenv('AWS_ACCOUNT_ID')

# CONFIG
BUCKET_NAME = f"bedrock-batch-{AWS_ACCOUNT_ID}-us-east-1"
REGION = "us-east-1"
COLLECTION_NAME = "nora_stress_test"
INPUT_CSV = "data/raw/amazon_products.csv"
CHUNK_ID_TO_TEST = 0
CHUNK_SIZE = 50000

def get_chunk_output_files(s3, chunk_id):
    # Find files for this chunk (assumes we saved job names mapped to chunk_id or scan)
    # Since we can't easily map job_name -> chunk_id without logs,
    # let's just pick the FIRST .out file we find in the output folder as a "Test Subject"
    # It doesn't strictly matter if it matches Chunk 0 CSV rows for a STRESS test 
    # (payload mismatch is fine for performance testing, IDs just need to be ints)
    
    prefix = "full-run/output/"
    objs = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix=prefix)
    keys = [o['Key'] for o in objs.get('Contents', []) if o['Key'].endswith('.out')]
    return keys[0] if keys else None

def main():
    print(f"--- STRESS TESTING QDRANT INGESTION ---")
    s3 = boto3.client('s3', region_name=REGION)
    db = ProductVectorDB()
    
    # 1. Setup Fresh Collection
    if db.client.collection_exists(COLLECTION_NAME):
        db.client.delete_collection(COLLECTION_NAME)
    
    # Use optimized config for bulk loading
    db.client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        optimizers_config={"indexing_threshold": 0} # Disable indexing during load
    )
    
    # 2. Download Data
    key = get_chunk_output_files(s3, CHUNK_ID_TO_TEST)
    if not key:
        print("No output files found!")
        return
        
    local_file = "data/stress_test.jsonl.out"
    print(f"Downloading {key}...")
    s3.download_file(BUCKET_NAME, key, local_file)
    
    # 3. Load 50k Embeddings
    print("Loading 50k embeddings...")
    embeddings = []
    with open(local_file, 'r', encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if "modelOutput" in d:
                embeddings.append(d["modelOutput"]["embedding"])
    
    print(f"Loaded {len(embeddings)} vectors.")
    # Duplicate if needed to hit 50k
    while len(embeddings) < 50000:
        embeddings.extend(embeddings[:50000-len(embeddings)])
    embeddings = embeddings[:50000] # Cap at 50k
    
    # 4. Generate Points (Synthetic Payload)
    points = []
    print("Generating PointStructs...")
    for i, vec in enumerate(embeddings):
        points.append(PointStruct(
            id=i, 
            vector=vec, 
            payload={"title": "Stress Test Item", "price": 99.99}
        ))
        
    # 5. TEST BATCH SIZES
    BATCH_SIZES = [1000, 2000, 5000, 10000]
    
    for size in BATCH_SIZES:
        print(f"\n--- Testing Batch Size: {size} ---")
        # Upsert first 'size' points
        subset = points[:size]
        
        start = time.perf_counter()
        try:
            db.client.upsert(
                collection_name=COLLECTION_NAME,
                points=subset
            )
            duration = time.perf_counter() - start
            print(f"✅ Success! Time: {duration:.2f}s | Speed: {size/duration:.0f} pts/sec")
        except Exception as e:
            print(f"❌ Failed! {e}")

if __name__ == "__main__":
    main()
