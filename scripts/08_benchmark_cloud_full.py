# scripts/08_benchmark_cloud_full.py
import sys
import os
import time
import numpy as np
import statistics
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, Range
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- CONFIG ---
CLOUD_URL = os.getenv('QDRANT_CLOUD_URL')
API_KEY = os.getenv('QDRANT_API_KEY')
COLLECTION_NAME = "nora_cloud_test"

# Sample Queries (pre-computed embeddings or dummies for speed test)
# Since we don't have the embedder locally initialized with AWS creds here, 
# we will use a random vector for speed test, and fetch a real vector from the DB 
# to simulate a "Red Scarf" query (by finding a scarf first).

def benchmark(name, func, n=20):
    times = []
    print(f"--- Benchmarking: {name} ---")
    try:
        # Warmup
        func()
        for i in range(n):
            start = time.perf_counter()
            func()
            end = time.perf_counter()
            t = (end - start) * 1000
            times.append(t)
            print(f"Run {i+1}: {t:.2f}ms", end="\r")
        
        print(f"\nAvg: {statistics.mean(times):.2f}ms | Min: {min(times):.2f}ms")
    except Exception as e:
        print(f"Error: {e}")

def main():
    print(f"Connecting to Qdrant Cloud...")
    client = QdrantClient(url=CLOUD_URL, api_key=API_KEY, timeout=60)
    
    info = client.get_collection(COLLECTION_NAME)
    print(f"Collection: {COLLECTION_NAME} ({info.points_count} vectors)")
    
    # 1. LATENCY BENCHMARK
    dummy_vector = np.random.rand(1024).tolist()
    
    def run_search():
        client.query_points(
            collection_name=COLLECTION_NAME,
            query=dummy_vector,
            limit=10
        )
    
    benchmark("Cloud Latency (Standard Search)", run_search, n=50)
    
    # 2. REAL ITEM SEARCH (Simulation)
    # We grab an existing item (e.g. ID 5) to use as a "query"
    # This simulates "Find similar to this product"
    print(f"\n--- Product Similarity Search ---")
    seed_item = client.retrieve(collection_name=COLLECTION_NAME, ids=[5])[0]
    print(f"Query Item: {seed_item.payload['title'][:60]}...")
    
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=seed_item.vector,
        limit=5
    ).points
    
    for i, hit in enumerate(results):
        print(f"{i+1}. [{hit.score:.3f}] {hit.payload['title'][:60]}... (${hit.payload['price']})")

if __name__ == "__main__":
    main()
