"""Process dataset using Bedrock BATCH inference - MEMORY EFFICIENT"""
import pandas as pd
import json
from pathlib import Path
import sys
import time
import os

sys.path.append(str(Path(__file__).parent.parent))
from dotenv import load_dotenv
from src.embeddings.bedrock_batch import BedrockBatchEmbedder
from src.database.qdrant_client import ProductVectorDB

load_dotenv()  # Load .env file
AWS_ACCOUNT_ID = os.getenv('AWS_ACCOUNT_ID')

def get_completed_chunks():
    """Get list of completed chunks WITHOUT loading data"""
    completed_chunks = []
    
    for chunk_num in range(1, 30):
        output_dir = Path(f"data/batch/output_chunk_{chunk_num}")
        
        if not output_dir.exists():
            continue
        
        jsonl_files = list(output_dir.glob("*.jsonl.out"))
        if jsonl_files:
            completed_chunks.append(chunk_num)
    
    if completed_chunks:
        print(f"✓ Found {len(completed_chunks)} completed chunks: {completed_chunks}\n")
    
    return set(completed_chunks)  # ✓ Only returns chunk numbers, not data!


def main():
    # 1. Load dataset
    df = pd.read_csv("data/raw/amazon_products.csv")
    df = df.dropna(subset=['title']).copy()
    if 'description' not in df.columns:
        df['description'] = ''
    
    products = df.to_dict('records')
    print(f"Loaded {len(products):,} products\n")
    
    # 2. Check which chunks are completed (NOT loading data)
    completed_chunks = get_completed_chunks()
    
    # 3. Initialize
    batch = BedrockBatchEmbedder()
    db = ProductVectorDB()
    db.create_collection(vector_size=1024)  # Create collection once
    
    # 4. Process remaining chunks AND upload each immediately
    batch_size = 50000
    timestamp = int(time.time())
    total_processed = len(completed_chunks) * 50000  # Approximate
    
    for i in range(0, len(products), batch_size):
        chunk = products[i:i+batch_size]
        chunk_num = i // batch_size + 1
        
        # Skip if already completed
        if chunk_num in completed_chunks:
            print(f"⏭️  Chunk {chunk_num}: Already completed, skipping")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing chunk {chunk_num}/{29} ({len(chunk):,} products)")
        print(f"{'='*60}")
        
        # Create input file
        input_file = f"data/batch/input_chunk_{chunk_num}.jsonl"
        Path("data/batch").mkdir(exist_ok=True)
        batch.create_batch_input_file(chunk, input_file)
        
        # Upload to S3
        s3_key = f"inputs/chunk_{chunk_num}_{timestamp}.jsonl"
        input_s3_uri = batch.upload_to_s3(input_file, s3_key)
        
        # Create batch job
        role_arn = f"arn:aws:iam::{os.getenv('AWS_ACCOUNT_ID')}:role/BedrockBatchInferenceRole"
        job_name = f"embeddings-chunk-{chunk_num}-{timestamp}"
        
        job_arn = batch.create_batch_job(input_s3_uri, job_name, role_arn)
        
        # Wait for completion
        result = batch.wait_for_job_completion(job_arn, poll_interval=60)
        
        if result['status'] == 'Completed':
            # Download results
            output_dir = f"data/batch/output_chunk_{chunk_num}"
            result_files = batch.download_results(result['output_s3'], output_dir)
            
            # Parse embeddings
            embeddings = batch.parse_batch_results(result_files)
            
            print(f"✓ Chunk {chunk_num} complete: {len(embeddings):,} embeddings")
            
            # ✓ UPLOAD TO QDRANT IMMEDIATELY (don't store in memory)
            print(f"Uploading chunk {chunk_num} to Qdrant...")
            batch_upload_size = 10000
            uploaded = 0
            
            for j in range(0, len(embeddings), batch_upload_size):
                batch_data = embeddings[j:j+batch_upload_size]
                db.upload_batch(batch_data)
                uploaded += len(batch_data)
            
            print(f"✓ Uploaded {uploaded:,} products from chunk {chunk_num}")
            
            # Free memory immediately
            del embeddings  # ✓ Clear this chunk from memory
            
            total_processed += uploaded
            print(f"📊 Total in Qdrant so far: ~{total_processed:,}")
        else:
            print(f"❌ Chunk {chunk_num} failed")
    
    # 5. Upload any previously completed chunks that weren't uploaded
    print(f"\n{'='*60}")
    print("UPLOADING PREVIOUSLY COMPLETED CHUNKS")
    print(f"{'='*60}")
    
    for chunk_num in sorted(completed_chunks):
        print(f"Uploading chunk {chunk_num} from disk...")
        output_dir = Path(f"data/batch/output_chunk_{chunk_num}")
        jsonl_files = list(output_dir.glob("*.jsonl.out"))
        
        # Load one chunk at a time
        embeddings = batch.parse_batch_results([str(f) for f in jsonl_files])
        
        # Upload immediately
        for j in range(0, len(embeddings), 10000):
            batch_data = embeddings[j:j+10000]
            db.upload_batch(batch_data)
        
        print(f"✓ Uploaded chunk {chunk_num}: {len(embeddings):,} products")
        del embeddings  # Free memory
    
    # 6. Verify
    info = db.get_collection_info()
    print(f"Total in Qdrant: {info.get('points_count', 0):,}")


if __name__ == "__main__":
    main()
