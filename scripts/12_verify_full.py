import time
import boto3
import json
from qdrant_client import QdrantClient

# --- Configuration ---
COLLECTION_NAME = "nora_products_full"
QDRANT_URL = "http://xxx:6333"
BEDROCK_MODEL_ID = "amazon.titan-embed-text-v2:0" 
REGION = "us-east-1"

def get_embedding(text):
    """Generates embedding using AWS Bedrock (Titan v2 1024-dim)."""
    # Initialize Bedrock client
    bedrock = boto3.client(service_name="bedrock-runtime", region_name=REGION)
    
    body = json.dumps({
        "inputText": text,
        "dimensions": 1024,
        "normalize": True
    })
    
    response = bedrock.invoke_model(
        body=body,
        modelId=BEDROCK_MODEL_ID,
        accept="application/json",
        contentType="application/json"
    )
    
    response_body = json.loads(response.get("body").read())
    return response_body.get("embedding")

def search_products(client, query_text, top_k=3):
    """Searches Qdrant collection using the new query_points API."""
    print(f"\nQuery: '{query_text}'")
    
    # 1. Vectorize
    start_time = time.time()
    try:
        vector = get_embedding(query_text)
    except Exception as e:
        print(f"   Bedrock Error: {e}")
        return
    embed_time = time.time() - start_time
    
    # 2. Search (Using query_points API)
    search_start = time.time()
    try:
        # Note: In newer clients, use 'query' instead of 'query_vector'
        # Returns a QueryResponse object, we access .points
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=top_k,
            with_payload=True
        )
        results = response.points
    except Exception as e:
        print(f"    Could not search Qdrant: {e}")
        return
    search_time = time.time() - search_start

    # 3. Print Results
    embed_ms = embed_time * 1000
    search_ms = search_time * 1000
    print(f"     Embed: {embed_ms:.1f} ms | Search: {search_ms:.1f} ms")
    
    if not results:
        print("    No results found.")
        return

    for i, hit in enumerate(results):
        product = hit.payload
        name = product.get("title", "Unknown Title")
        price = product.get("price", "N/A")
        url = product.get("productURL", "No URL")
        
        # Truncate long titles for display
        display_name = (name[:60] + '..') if len(name) > 60 else name
        
        print(f"   {i+1}. [{hit.score:.4f}] {display_name} (${price})")
        # print(f"       {url}")

if __name__ == "__main__":
    print(f"🚀 Connecting to {QDRANT_URL} checking '{COLLECTION_NAME}'...")
    
    client = QdrantClient(url=QDRANT_URL)
    
    # Verify connection and collection count
    try:
        info = client.get_collection(COLLECTION_NAME)
        print(f" Collection found: {info.points_count:,} points")
    except Exception as e:
        print(f" Could not get collection info: {e}")
        exit(1)
    
    # Test Queries
    test_queries = [
        "red running shoes for men",
        "modern leather sofa living room",
        "wireless noise cancelling headphones",
        "organic dog food grain free"
    ]
    
    for q in test_queries:
        search_products(client, q)
