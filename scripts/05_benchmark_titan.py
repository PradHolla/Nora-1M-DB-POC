# scripts/05_benchmark_titan.py
import sys
import os
import time
import numpy as np
import statistics
from qdrant_client.models import Filter, FieldCondition, Range, MatchValue

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.database.qdrant_client import ProductVectorDB

COLLECTION_NAME = "nora_batch_test"

def benchmark(name, func, n=10): # Reduced N
    times = []
    print(f"--- Benchmarking: {name} ---")
    
    try:
        print("Warmup...", end="", flush=True)
        func()
        print(" Done.")
        
        for i in range(n):
            print(f"Run {i+1}/{n}...", end="", flush=True)
            start = time.perf_counter()
            func()
            end = time.perf_counter()
            t = (end - start) * 1000
            times.append(t)
            print(f" {t:.2f}ms")
            
        avg = statistics.mean(times)
        print(f"Avg: {avg:.2f}ms")
        return avg
    except Exception as e:
        print(f"\nFAILED: {e}")
        return 0

def main():
    db = ProductVectorDB()
    client = db.client
    
    # Check count
    info = client.get_collection(COLLECTION_NAME)
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Total Vectors: {info.points_count}")
    print(f"Indexed Vectors: {info.indexed_vectors_count}")
    
    # Generate dummy vector
    vector = np.random.rand(1024).tolist()
    norm = np.linalg.norm(vector)
    vector = (vector / norm).tolist()
    
    # 1. Standard Search
    def run_search():
        client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=10
        )
    benchmark("Standard Search (Limit 10)", run_search, n=100)

    # 2. Filtered Search (Price < 50)
    price_filter = Filter(
        must=[FieldCondition(key="price", range=Range(lt=50.0))]
    )
    def run_filtered_search():
        client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            query_filter=price_filter,
            limit=10
        )
    benchmark("Filtered Search (Price < 50)", run_filtered_search, n=100)
    
    # 3. Heavy Filter (Category = 104)
    cat_filter = Filter(
        must=[FieldCondition(key="category_id", match=MatchValue(value=104))]
    )
    def run_category_search():
        client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            query_filter=cat_filter,
            limit=10
        )
    benchmark("Category Search (ID=104)", run_category_search, n=100)

if __name__ == "__main__":
    main()
