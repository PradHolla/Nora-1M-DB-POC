# scripts/01_tracer_bullet.py
import sys
import os
import pandas as pd
import time
from qdrant_client.models import PointStruct

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# IMPORT YOUR ACTUAL CLASSES
from src.embeddings.bedrock_embedder import BedrockEmbedder
from src.database.qdrant_client import ProductVectorDB  # Changed from QdrantDatabase

def main():
    # 1. Load ONE item
    print("--- 1. Loading 1 item ---")
    df = pd.read_csv('data/raw/amazon_products_10k.csv', nrows=1)
    row = df.iloc[0]
    print(f"Item: {row['title'][:50]}...")

    # 2. Embed
    print("\n--- 2. Generating Embedding ---")
    embedder = BedrockEmbedder()
    
    # We construct the text manually here for the test
    text_to_embed = f"{row['title']} Category: {row['category_id']}"
    
    # Use your class's existing method but wrapped for single text
    # Since you don't have get_embedding, we hack it using your existing method
    print("Calling Bedrock...")
    dummy_product = {'title': text_to_embed}
    result = embedder.generate_single_embedding(dummy_product, index=0)
    
    if not result:
        print("Embedding failed")
        sys.exit(1)
        
    vector = result['embedding']
    print(f"Vector generated. Length: {len(vector)}")

    # 3. Upsert to Qdrant
    print("\n--- 3. Upserting to Qdrant ---")
    db = ProductVectorDB()
    collection_name = "nora_tracer"
    
    # Force fresh start
    print(f"Recreating collection '{collection_name}'...")
    db.client.recreate_collection(
        collection_name=collection_name,
        vectors_config=db.client.get_collection(collection_name="products").config.params.vectors if db.client.collection_exists("products") else None
        # Simpler: just use vector params directly if previous line is too complex
    )
    # Actually simpler way since we know the config:
    from qdrant_client.models import VectorParams, Distance
    db.client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=len(vector), distance=Distance.COSINE)
    )
    
    payload = {
        "asin": str(row['asin']),
        "title": str(row['title']),
        "price": float(row['price']),
        "imgUrl": str(row['imgUrl']),
        "productURL": str(row['productURL']),
        "category_id": int(row['category_id']), # Forces numpy.int64 -> python int
        "stars": float(row['stars']),
        "reviews": int(row['reviews'])          # Forces numpy.int64 -> python int
    }
    
    point = PointStruct(
        id=0, # Simple integer ID for tracer bullet
        vector=vector,
        payload=payload
    )
    
    db.client.upsert(
        collection_name=collection_name,
        points=[point]
    )
    print("Upsert successful.")

    # 4. Search / Retrieve
    print("\n--- 4. Verifying Retrieval ---")
    time.sleep(1) 
    
    results = db.client.retrieve(collection_name=collection_name, ids=[0])
    
    if results:
        res = results[0]
        print(f"Found item: {res.payload['title'][:50]}...")
        print(f"Price: {res.payload['price']}")
        print(f"URL: {res.payload['productURL']}")
        print(res)
    else:
        print("CRITICAL: Item not found after upsert.")

if __name__ == "__main__":
    main()
