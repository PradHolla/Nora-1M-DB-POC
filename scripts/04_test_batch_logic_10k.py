# scripts/04_test_batch_logic_10k_TITAN.py
import sys
import os
import pandas as pd
import json
import boto3
import time
from dotenv import load_dotenv
# Add project root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.database.qdrant_client import ProductVectorDB
from qdrant_client.models import PointStruct, VectorParams, Distance

load_dotenv()  # Load .env file

AWS_ACCOUNT_ID = os.getenv('AWS_ACCOUNT_ID')

# --- CONFIGURATION ---
# UPDATE THESE TWO WITH YOUR ACTUAL VALUES
BUCKET_NAME = f"bedrock-batch-{AWS_ACCOUNT_ID}-us-east-1" # Your bucket
ROLE_ARN = f"arn:aws:iam::{AWS_ACCOUNT_ID}:role/BedrockBatchInferenceRole" # Your role

REGION = "us-east-1"
INPUT_CSV = "data/raw/amazon_products_10k.csv"
JOB_NAME_PREFIX = "nora-test-titan"
COLLECTION_NAME = "nora_batch_test"

def main():
    print(f"--- 1. PREPARING INPUT FOR TITAN V2 BATCH ---")
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} rows.")
    
    # Prepare input file
    input_file = "data/batch/10k_input_titan.jsonl"
    os.makedirs("data/batch", exist_ok=True)
    
    print(f"Writing {input_file}...")
    with open(input_file, 'w') as f:
        for idx, row in df.iterrows():
            text = f"{row['title']} Category: {row['category_id']}"
            
            # TITAN V2 FORMAT (Simple & Reliable)
            body = {
                "recordId": str(idx),
                "modelInput": {
                    "inputText": text,
                    "dimensions": 1024,
                    "normalize": True
                }
            }
            f.write(json.dumps(body) + "\n")

    # Upload to S3
    s3 = boto3.client('s3', region_name=REGION)
    s3_input_key = f"batch-test/input/10k_input_titan.jsonl"
    print(f"Uploading to s3://{BUCKET_NAME}/{s3_input_key}...")
    s3.upload_file(input_file, BUCKET_NAME, s3_input_key)

    print(f"\n--- 2. SUBMITTING BATCH JOB ---")
    bedrock = boto3.client('bedrock', region_name=REGION)
    
    timestamp = int(time.time())
    job_name = f"{JOB_NAME_PREFIX}-{timestamp}"
    input_uri = f"s3://{BUCKET_NAME}/{s3_input_key}"
    output_uri = f"s3://{BUCKET_NAME}/batch-test/output/"
    
    # Use Titan Embeddings V2
    model_id = "amazon.titan-embed-text-v2:0"
    
    response = bedrock.create_model_invocation_job(
        jobName=job_name,
        roleArn=ROLE_ARN,
        modelId=model_id,
        inputDataConfig={"s3InputDataConfig": {"s3Uri": input_uri}},
        outputDataConfig={"s3OutputDataConfig": {"s3Uri": output_uri}}
    )
    
    job_arn = response['jobArn']
    print(f"Job Submitted! ARN: {job_arn}")
    
    # Poll for completion
    print("Waiting for job completion (polling every 30s)...")
    while True:
        status_resp = bedrock.get_model_invocation_job(jobIdentifier=job_arn)
        status = status_resp['status']
        print(f"Status: {status}...", end="\r")
        
        if status in ['Completed', 'Failed', 'Stopped']:
            print(f"\nFinal Status: {status}")
            break
        time.sleep(30)
        
    if status != 'Completed':
        print(f"Job Failed. Message: {status_resp.get('message')}")
        sys.exit(1)
        
    print("Job Completed!")
    
    print(" 3. DOWNLOADING RESULTS ")
    output_s3_uri = status_resp['outputDataConfig']['s3OutputDataConfig']['s3Uri']
    # The output URI is a folder. The file is inside.
    output_prefix = output_s3_uri.replace(f"s3://{BUCKET_NAME}/", "")
    
    # List to find the exact file
    objs = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix=output_prefix)
    output_key = [o['Key'] for o in objs.get('Contents', []) if o['Key'].endswith('.out')][0]
    
    local_output_file = "data/batch/10k_output_titan.jsonl.out"
    print(f"Downloading {output_key} -> {local_output_file}...")
    s3.download_file(BUCKET_NAME, output_key, local_output_file)
    
    print("\n 4. JOINING & UPSERTING TO QDRANT ")
    # Load Embeddings Map
    embeddings_map = {}
    with open(local_output_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            # Titan V2 Output format
            if "modelOutput" in data and "embedding" in data["modelOutput"]:
                embeddings_map[data['recordId']] = data["modelOutput"]["embedding"]

    print(f"Loaded {len(embeddings_map)} embeddings from batch output.")
    
    # Connect to Qdrant
    db = ProductVectorDB()
    if db.client.collection_exists(COLLECTION_NAME):
        db.client.delete_collection(COLLECTION_NAME)
        
    db.client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
    )
    
    # Join & Upsert
    batch_points = []
    total_upserted = 0
    
    for idx, row in df.iterrows():
        str_id = str(idx)
        if str_id in embeddings_map:
            try:
                # Safe Payload Construction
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
            except Exception as e:
                pass # Skip bad rows
                
        if len(batch_points) >= 1000:
            db.client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
            total_upserted += len(batch_points)
            batch_points = []
            print(f"Upserted {total_upserted} items...")
            
    if batch_points:
        db.client.upsert(collection_name=COLLECTION_NAME, points=batch_points)
        total_upserted += len(batch_points)

    print(f"\nSUCCESS! Total Upserted: {total_upserted}")
    print(f"Collection: {COLLECTION_NAME}")

if __name__ == "__main__":
    main()
