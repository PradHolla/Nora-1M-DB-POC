from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

print("=== QDRANT STATUS ===\n")

# 1. List all collections
collections = client.get_collections()
print(f"Total collections: {len(collections.collections)}")

if len(collections.collections) == 0:
    print("Qdrant is EMPTY - Ready for fresh start!\n")
else:
    print("\nCollections found:")
    for collection in collections.collections:
        print(f"Collection: {collection.name}")
        
        # Get details
        info = client.get_collection(collection.name)
        print(f"   - Points: {info.points_count:,}")
        print(f"   - Vectors: {info.vectors_count:,}")
        print(f"   - Status: {info.status}")
        
        # Sample a point to see payload
        try:
            points = client.scroll(
                collection_name=collection.name,
                limit=1,
                with_payload=True,
                with_vectors=False
            )
            if points[0]:
                sample = points[0][0]
                print(f"   - Sample ID: {sample.id}")
                print(f"   - Sample Payload: {sample.payload}")
        except Exception as e:
            print(f"   - Error reading points: {e}")
