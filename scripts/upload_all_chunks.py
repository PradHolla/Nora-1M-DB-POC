from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.embeddings.bedrock_batch import BedrockBatchEmbedder
from src.database.qdrant_client import ProductVectorDB


def main():
    batch = BedrockBatchEmbedder()
    db = ProductVectorDB()
    
    # Create collection
    print("Creating Qdrant collection...")
    db.create_collection(vector_size=1024)
    print("Collection ready\n")
    
    total_uploaded = 0
    
    # Process all 29 chunks
    for chunk_num in range(1, 30):
        output_dir = Path(f"data/batch/output_chunk_{chunk_num}")
        
        if not output_dir.exists():
            print(f"Chunk {chunk_num}: Not found")
            continue
        
        jsonl_files = list(output_dir.glob("*.jsonl.out"))
        if not jsonl_files:
            print(f"Chunk {chunk_num}: No output files")
            continue
        
        print(f"{'='*60}")
        print(f"Processing chunk {chunk_num}/29")
        print(f"{'='*60}")
        
        # Parse embeddings
        embeddings = batch.parse_batch_results([str(f) for f in jsonl_files])
        print(f"Parsed {len(embeddings):,} embeddings")
        
        # Upload with FIXED batch size (2500 = ~32MB, safe for Qdrant)
        batch_size = 2500
        chunk_uploaded = 0
        
        print(f"Uploading in batches of {batch_size}...")
        for i in range(0, len(embeddings), batch_size):
            batch_data = embeddings[i:i+batch_size]
            uploaded = db.upload_batch(batch_data, batch_size=batch_size)
            chunk_uploaded += uploaded
            
            # Progress indicator
            if (i // batch_size) % 5 == 0:  # Print every 5 batches
                print(f"  Progress: {chunk_uploaded:,}/{len(embeddings):,}")
        
        total_uploaded += chunk_uploaded
        print(f"Chunk {chunk_num} uploaded: {chunk_uploaded:,} products")
        print(f"Total uploaded so far: {total_uploaded:,}\n")
        
        # Free memory
        del embeddings
    
    # Final verification
    info = db.get_collection_info()
    print(f"Expected: 1,426,336 products")
    print(f"In Qdrant: {info.get('points_count', 0):,} products")
    
    if info.get('points_count', 0) > 1400000:
        print("\n🎉 SUCCESS! All products uploaded!")
    else:
        print("Some products missing. Check for errors above.")


if __name__ == "__main__":
    main()
