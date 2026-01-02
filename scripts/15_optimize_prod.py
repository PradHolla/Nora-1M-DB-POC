import time
from qdrant_client import QdrantClient, models

# --- CONFIG ---
QDRANT_URL = "http://xxx:6333" 
COLLECTION_NAME = "nora_products_full"

def enable_quantization():
    client = QdrantClient(url=QDRANT_URL)
    
    print(f"Enabling Scalar Quantization (INT8) on {QDRANT_URL}...")
    
    # 1. Update Config
    client.update_collection(
        collection_name=COLLECTION_NAME,
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                always_ram=True  # Force cached in RAM for speed
            )
        )
    )
    print("Config updated. Server is now compressing vectors in background.")
    
    # 2. Monitor
    print("Watching optimization status...")
    while True:
        info = client.get_collection(COLLECTION_NAME)
        status = info.status
        opt_status = info.optimizer_status
        
        print(f"   Status: {status.name} | Optimizer: {opt_status}", end="\r")
        
        if status == models.CollectionStatus.GREEN and str(opt_status) == "ok":
            print("Optimization Complete")
            break
        
        time.sleep(5)

if __name__ == "__main__":
    enable_quantization()
