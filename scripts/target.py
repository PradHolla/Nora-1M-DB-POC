import time
import requests
import json
import uuid
import boto3
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

# --- CONFIG ---
QDRANT_URL = "http://localhost:6333" 
COLLECTION_NAME = "nora_products_full"
BEDROCK_MODEL = "amazon.titan-embed-text-v2:0"

client = QdrantClient(url=QDRANT_URL)
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

def get_target_search(query, offset=0):
    print(f"Querying Target API: '{query}' (Offset {offset})...")
    
    # This is the "Magic" internal API endpoint Target uses
    url = "https://redsky.target.com/redsky_aggregations/v1/web/plp_search_v2"
    
    params = {
        "key": "9f36aeafbe60771e321a7cc95a78140772ab3e96", # Public key found in their JS
        "channel": "WEB",
        "count": 24, # Items per page
        "keyword": query,
        "offset": offset,
        "pricing_store_id": "3991", # Example Store ID
        "visitor_id": "01760000000000000000000000000000"
    }
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/91.0.4472.124 Safari/537.36",
    }
    
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        if resp.status_code != 200:
            print(f"   API Blocked: {resp.status_code}")
            return []
            
        data = resp.json()
        items = []
        
        # Parse nested JSON
        try:
            products = data['data']['search']['products']
            for p in products:
                title = p['item']['product_description']['title']
                price = p.get('price', {}).get('current_retail', 0.0)
                url = p['item']['enrichment']['buy_url']
                img = p['item']['enrichment']['images']['primary_image_url']
                
                items.append({
                    "title": title,
                    "price": price,
                    "productURL": url,
                    "imageURL": img,
                    "category": query,
                    "source": "target_api"
                })
        except:
            pass
            
        print(f"   Found {len(items)} items.")
        return items
        
    except Exception as e:
        print(f"    Error: {e}")
        return []

def embed_and_upsert(products):
    # (Same embed code as before...)
    if not products: return
    print(f"   Embedding {len(products)} vectors...")
    points = []
    for p in products:
        try:
            body = json.dumps({"inputText": p['title'], "dimensions": 1024, "normalize": True})
            resp = bedrock.invoke_model(modelId=BEDROCK_MODEL, body=body)
            vector = json.loads(resp['body'].read())['embedding']
            
            p_id = str(uuid.uuid5(uuid.NAMESPACE_URL, p['productURL']))
            points.append(PointStruct(id=p_id, vector=vector, payload=p))
        except: continue
    
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"   Upserted {len(points)} items.")

def run():
    keywords = ["scarf wool", "running shoes", "coffee maker"]
    for kw in keywords:
        # Loop 5 pages (Target uses offset 0, 24, 48...)
        for offset in [0, 24, 48, 72, 96]:
            items = get_target_search(kw, offset)
            if not items: break
            embed_and_upsert(items)
            time.sleep(2)

if __name__ == "__main__":
    run()
