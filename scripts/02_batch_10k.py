# scripts/02_batch_10k.py
import sys
import os
import pandas as pd
import json
from tqdm import tqdm
from qdrant_client.models import PointStruct, VectorParams, Distance

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.embeddings.bedrock_embedder import BedrockEmbedder
from src.database.qdrant_client import ProductVectorDB

# CONFIG
INPUT_FILE = 'data/raw/amazon_products_10k.csv'
COLLECTION_NAME = 'nora_products_10k'
EMBEDDINGS_FILE = 'data/processed/embeddings_10k_cache.json' # Save money by caching

def main():
    print(f"Starting Batch Process for {INPUT_FILE}")
    
    # 1. Load Data
    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} products.")
    
    # 2. Check for cached embeddings to save $$$
    products_to_embed = []
    cached_embeddings = {}
    
    if os.path.exists(EMBEDDINGS_FILE):
        print("Found cached embeddings. Loading...")
        with open(EMBEDDINGS_FILE, 'r') as f:
            cached_data = json.load(f)
            # Convert list back to dict for fast lookup by ID
            for item in cached_data:
                cached_embeddings[str(item['id'])] = item
        print(f"Loaded {len(cached_embeddings)} cached items.")

    # 3. Prepare list for embedding
    # We will use the dataframe index as the ID
    for idx, row in df.iterrows():
        str_id = str(idx)
        if str_id not in cached_embeddings:
            # Construct product dict exactly as BedrockEmbedder expects
            products_to_embed.append({
                'id': idx, # Integer ID for internal tracking
                'title': str(row['title']),
                'category': str(row['category_id']),
                'brand': '', # CSV doesn't have brand, that's fine
                'description': '', # CSV doesn't have description
                # Pass other fields for metadata payload later
                'payload_data': {
                    "asin": str(row['asin']),
                    "price": float(row['price']) if pd.notna(row['price']) else 0.0,
                    "imgUrl": str(row['imgUrl']),
                    "productURL": str(row['productURL']),
                    "stars": float(row['stars']) if pd.notna(row['stars']) else 0.0,
                    "reviews": int(row['reviews']) if pd.notna(row['reviews']) else 0,
                    "category_id": int(row['category_id'])
                }
            })

    # 4. Generate Embeddings (only for new items)
    embedder = BedrockEmbedder()
    if products_to_embed:
        print(f"Generating embeddings for {len(products_to_embed)} new items...")
        
        # Using your existing batch method
        # Note: Your class expects specific keys. create_embedding_text uses 'title', 'category', etc.
        new_results = embedder.generate_embeddings_batch(products_to_embed, max_workers=50)
        
        # Merge new results into cache
        for res in new_results:
            # We need to attach the payload data back because BedrockEmbedder might strip it
            # Find original input to get payload_data
            original = next((p for p in products_to_embed if str(p['id']) == str(res['id'])), None)
            if original:
                res['metadata'] = original['payload_data']
                # Add title back to metadata since we want it in DB
                res['metadata']['title'] = original['title']
                
            cached_embeddings[str(res['id'])] = res
            
        # Save cache immediately
        print("Saving embeddings to cache...")
        with open(EMBEDDINGS_FILE, 'w') as f:
            json.dump(list(cached_embeddings.values()), f)
    else:
        print("All items already embedded!")

    # 5. Upsert to Qdrant
    print(f"Upserting {len(cached_embeddings)} items to Qdrant")
    db = ProductVectorDB()
    
    # Initialize collection if not exists
    if not db.client.collection_exists(COLLECTION_NAME):
        print(f"Creating collection {COLLECTION_NAME}...")
        db.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE)
        )

    # Convert cached dict back to list for batch processing
    all_items = list(cached_embeddings.values())
    
    # Batch upsert
    batch_size = 1000
    total_uploaded = 0
    
    for i in tqdm(range(0, len(all_items), batch_size), desc="Upserting"):
        batch = all_items[i:i+batch_size]
        points = []
        
        for item in batch:
            # Ensure ID is integer
            try:
                p_id = int(item['id'])
                # Ensure payload types are native Python (safety check)
                payload = item['metadata']
                # Double check critical fields
                payload['category_id'] = int(payload['category_id'])
                
                points.append(PointStruct(
                    id=p_id,
                    vector=item['embedding'],
                    payload=payload
                ))
            except Exception as e:
                print(f"Skipping item {item.get('id')}: {e}")
                continue
        
        if points:
            db.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            total_uploaded += len(points)

    print(f"Uploaded {total_uploaded} items to collection '{COLLECTION_NAME}'.")

if __name__ == "__main__":
    main()
