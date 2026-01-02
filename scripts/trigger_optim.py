from qdrant_client import QdrantClient
from qdrant_client.models import OptimizersConfigDiff

client = QdrantClient(url="http://localhost:6333")

# Send empty update to trigger optimizers
client.update_collection(
    collection_name="nora_products_full",
    optimizer_config=OptimizersConfigDiff()  # Empty config triggers it
)

print("Optimizer triggered")
