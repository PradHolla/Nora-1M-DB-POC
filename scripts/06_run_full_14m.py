# scripts/06_run_full_14m_parallel.py
import sys
import os
import pandas as pd
import json
import boto3
import time
import shutil
from pathlib import Path
from qdrant_client.models import PointStruct, VectorParams, Distance
from dotenv import load_dotenv
# Add project root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.database.qdrant_client import ProductVectorDB

load_dotenv()  # Load .env file

AWS_ACCOUNT_ID = os.getenv('AWS_ACCOUNT_ID')

# --- CONFIG ---
BUCKET_NAME = f"bedrock-batch-{AWS_ACCOUNT_ID}-us-east-1"
ROLE_ARN = f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/BedrockBatchInferenceRole"
REGION = "us-east-1"
INPUT_CSV = "data/raw/amazon_products.csv"
COLLECTION_NAME = "nora_products_full"
CHUNK_SIZE = 50000 # Strict Bedrock Limit

def submit_job(chunk_id, chunk_df, s3, bedrock):
    print(f"preparing chunk {chunk_id}...")
    input_file = f"data/batch/chunk_{chunk_id}_input.jsonl"
    os.makedirs("data/batch", exist_ok=True)
    
    with open(input_file, 'w') as f:
        for idx, row in chunk_df.iterrows():
            title = str(row['title']) if pd.notna(row['title']) else ""
            cat_id = str(row['category_id']) if pd.notna(row['category_id']) else ""
            text = f"{title} Category: {cat_id}"[:8000] # Safety trim
            
            body = {
                "recordId": str(idx),
                "modelInput": {
                    "inputText": text,
                    "dimensions": 1024,
                    "normalize": True
                }
            }
            f.write(json.dumps(body) + "\n")

    s3_key = f"full-run/input/chunk_{chunk_id}.jsonl"
    s3.upload_file(input_file, BUCKET_NAME, s3_key)
    
    timestamp = int(time.time())
    job_name = f"nora-{chunk_id}-{timestamp}"
    input_uri = f"s3://{BUCKET_NAME}/{s3_key}"
    output_uri = f"s3://{BUCKET_NAME}/full-run/output/"
    
    resp = bedrock.create_model_invocation_job(
        jobName=job_name,
        roleArn=ROLE_ARN,
        modelId="amazon.titan-embed-text-v2:0",
        inputDataConfig={"s3InputDataConfig": {"s3Uri": input_uri}},
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": output_uri}}
    )
    return resp['jobArn']

def process_results(chunk_id, chunk_df, s3, bucket, output_prefix, db):
    print(f"Processing results for chunk {chunk_id}...")
    objs = s3.list_objects_v2(Bucket=bucket, Prefix=output_prefix)
    output_keys = [o['Key'] for o in objs.get('Contents', []) if o['Key'].endswith('.out')]
    
    embeddings_map = {}
    for key in output_keys:
        local_out = f"data/batch/chunk_{chunk_id}_{Path(key).name}"
        s3.download_file(bucket, key, local_out)
        with open(local_out, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                if "modelOutput" in data:
                    embeddings_map[data['recordId']] = data["modelOutput"]["embedding"]

    batch_points = []
    for idx, row in chunk_df.iterrows():
        if str(idx) in embeddings_map:
            try:
                payload = {
                    "asin": str(row['asin']),
                    "title": str(row['title']),
                    "price": float(row['price']) if pd.notna(row['price']) else 0.0,
                    "productURL": str(row['productURL']),
                    "imgUrl": str(row['imgUrl']),
                    "category_id": int(row['category_id']) if pd.notna(row['category_id']) else 0,
                    "stars": float(row['stars']) if pd.notna(row['stars']) else 0.0,
                    "reviews": int(row['reviews']) if pd.notna(row['reviews']) else 0
                }
                batch_points.append(PointStruct(
                    id=int(idx),
                    vector=embeddings_map[str(idx)],
                    payload=payload
                ))
            except: pass
            
        if len(batch_points) >= 1000:
            db.client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
            batch_points = []
            
    if batch_points:
        db.client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
    print(f"Chunk {chunk_id} Upserted.")

def main():
    print("--- STARTING PARALLEL FULL RUN (50k chunks) ---")
    s3 = boto3.client('s3', region_name=REGION)
    bedrock = boto3.client('bedrock', region_name=REGION)
    db = ProductVectorDB()
    
    # Init DB
    # if db.client.collection_exists(COLLECTION_NAME):
    #     db.client.delete_collection(COLLECTION_NAME)
    # db.client.create_collection(COLLECTION_NAME, vectors_config=VectorParams(size=1024, distance=Distance.COSINE))

    # 1. READ ALL CHUNKS (Lazy load logic)
    # We will submit ALL jobs first (queue them up)
    active_jobs = [] # [(chunk_id, chunk_df, job_arn)]
    
    chunk_iter = pd.read_csv(INPUT_CSV, chunksize=CHUNK_SIZE)
    global_offset = 0
    
    print("Submitting Batch Jobs...")
    FAILED_CHUNKS = [23, 24, 25]

    for i, chunk_df in enumerate(chunk_iter):
        # Fix Index
        chunk_df.index = range(global_offset, global_offset + len(chunk_df))
        
        # --- NEW LOGIC START ---
        if i not in FAILED_CHUNKS:
            # Skip chunks that are already submitted/processed
            global_offset += len(chunk_df)
            continue
        # --- NEW LOGIC END ---

        try:
            arn = submit_job(i, chunk_df, s3, bedrock)
            active_jobs.append({
                "id": i,
                "df": chunk_df,
                "arn": arn,
                "status": "Submitted"
            })
            print(f"Submitted Chunk {i} -> {arn}")
            time.sleep(2) 
        except Exception as e:
            print(f"Failed to submit chunk {i}: {e}")
        
        global_offset += len(chunk_df)

    print(f"All {len(active_jobs)} jobs submitted. Entering Polling Loop...")
    
    # 2. POLL & PROCESS
    # Loop until all completed
    completed_count = 0
    while completed_count < len(active_jobs):
        for job in active_jobs:
            if job["status"] in ["Completed", "Failed"]:
                continue
                
            try:
                resp = bedrock.get_model_invocation_job(jobIdentifier=job["arn"])
                status = resp['status']
                
                if status == "Completed":
                    print(f"Job {job['id']} Completed! Processing...")
                    output_uri = resp['outputDataConfig']['s3OutputDataConfig']['s3Uri']
                    prefix = output_uri.replace(f"s3://{BUCKET_NAME}/", "")
                    
                    process_results(job['id'], job['df'], s3, BUCKET_NAME, prefix, db)
                    job["status"] = "Completed"
                    completed_count += 1
                    
                elif status == "Failed":
                    print(f"Job {job['id']} Failed: {resp.get('message')}")
                    job["status"] = "Failed"
                    completed_count += 1
                    
                # If InProgress, just continue
                
            except Exception as e:
                print(f"Error polling job {job['id']}: {e}")
                
        time.sleep(60) # Poll every minute
        print(f"Progress: {completed_count}/{len(active_jobs)} chunks finished...", end="\r")

    print("FULL RUN COMPLETE.")

if __name__ == "__main__":
    main()
