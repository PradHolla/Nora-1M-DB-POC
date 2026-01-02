import sys
import os
import time

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.embeddings.bedrock_embedder import BedrockEmbedder
from src.database.qdrant_client import ProductVectorDB

COLLECTION_NAME = 'nora_products_full'

def main():
    print(f"--- Testing Search on '{COLLECTION_NAME}' ---")
    
    db = ProductVectorDB()
    embedder = BedrockEmbedder()
    
    # 1. Check count
    info = db.client.get_collection(COLLECTION_NAME)
    print(f"Total items in DB: {info.points_count}")
    
    # 2. Search Queries
    queries = [
        "red scarf",
        "wireless gaming mouse",
        "luggage for travel" 
    ]
    
    for q in queries:
        print(f"Searching for: '{q}'")
        
        # Embed query
        # We need a simple get_embedding method. 
        # If your class doesn't have it, we hack it again:
        dummy = {'title': q}
        res = embedder.generate_single_embedding(dummy, 0)
        vector = res['embedding']
        
        search_start = time.time()
        # Search
        results = db.client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,  # In new API, it's just 'query', not 'query_vector'
            limit=3,
            with_payload=True
        ).points  # Note: .points attribute contains the list of hits

        search_time = time.time() - search_start
        print(f"   Search Time: {search_time * 1000:.2f}ms")

        for i, hit in enumerate(results):
            p = hit.payload
            print(f"   {i+1}. [{hit.score:.3f}] {p.get('title')[:60]}... (${p.get('price')})")
            print(f"      URL: {p.get('productURL')}")

if __name__ == "__main__":
    main()