import json
import uuid
import boto3
import random
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

QDRANT_URL = "http://localhost:6333" 
COLLECTION_NAME = "nora_products_full"
BEDROCK_EMBED_MODEL = "amazon.titan-embed-text-v2:0"

# UPDATED: Using Kimi K2 Thinking
BEDROCK_GEN_MODEL = "moonshot.kimi-k2-thinking"

client = QdrantClient(url=QDRANT_URL)
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

def _extract_text(resp_body: dict) -> str | None:
    """Return the first usable text block from various Bedrock payload shapes."""

    # Common Bedrock chat format
    output = resp_body.get("output") or {}
    if isinstance(output, dict):
        # Anthropic-like / Messages style
        message = output.get("message") or {}
        content = message.get("content") or []
        text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        if text_parts:
            return "".join(text_parts).strip()

        # Simple text field
        if isinstance(output.get("text"), str) and output["text"].strip():
            return output["text"].strip()

    # OpenAI-like choices array
    choices = resp_body.get("choices") or []
    for choice in choices:
        msg = choice.get("message") or {}
        if isinstance(msg.get("content"), str) and msg["content"].strip():
            return msg["content"].strip()

    # Direct message/content fields
    if isinstance(resp_body.get("message"), str) and resp_body["message"].strip():
        return resp_body["message"].strip()
    if isinstance(resp_body.get("content"), str) and resp_body["content"].strip():
        return resp_body["content"].strip()

    return None


def _extract_json_array(text: str):
    """Pull the first JSON array from text, or return [] on failure."""

    # Prefer explicit fenced json blocks if present
    fenced = re.search(r"```json\s*(\[.*?\])\s*```", text, flags=re.S)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback: first array substring
    array_match = re.search(r"\[\s*\{.*?\}\s*\]", text, flags=re.S)
    if array_match:
        try:
            return json.loads(array_match.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: maybe the whole text is JSON
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    print("Failed to parse JSON array from model response.")
    return []


def generate_products(category, count=10):
    print(f"Asking Kimi K2 to invent {count} '{category}' products...")
    
    prompt = f"""
    You are a product database generator. 
    Generate {count} realistic e-commerce product listings for the category "{category}".
    
    Output Format: ONLY a valid JSON array of objects. Do not write "Here is the JSON" or any intro/outro.
    
    Each object must have:
    - title: A realistic, descriptive product title (include brand names like Sony, Nike, Razer etc. if appropriate).
    - price: A float between 20.00 and 500.00.
    - productURL: A fake but realistic URL (e.g. https://amazon.com/dp/B08...)
    - imageURL: A placeholder URL (e.g. https://via.placeholder.com/300?text=Product)
    - category: "{category}"
    """
    
    # Kimi likely follows the standard Messages API format for Bedrock
    body = json.dumps({
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 4096,
        "temperature": 0.7,
        "top_p": 0.9
    })
    
    resp = bedrock.invoke_model(modelId=BEDROCK_GEN_MODEL, body=body)
    resp_body = json.loads(resp['body'].read())

    text = _extract_text(resp_body)
    if not text:
        print(f"   Unknown response format: {resp_body.keys()}")
        return []

    return _extract_json_array(text)

def embed_and_upsert(products):
    if not products: return
    print(f"   Embedding {len(products)} vectors...")
    points = []
    
    for p in products:
        try:
            p['source'] = 'synthetic_kimi' # Tracking source
            
            body = json.dumps({"inputText": p['title'], "dimensions": 1024, "normalize": True})
            resp = bedrock.invoke_model(modelId=BEDROCK_EMBED_MODEL, body=body)
            vector = json.loads(resp['body'].read())['embedding']
            
            p_id = str(uuid.uuid5(uuid.NAMESPACE_URL, p['productURL']))
            points.append(PointStruct(id=p_id, vector=vector, payload=p))
        except: continue
        
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"   Upserted {len(points)} items.")

def process_category(category, count=10):
    """Generate and upsert products for a single category."""
    try:
        products = generate_products(category, count)
        embed_and_upsert(products)
        return len(products)
    except Exception as e:
        print(f"   Error processing '{category}': {e}")
        return 0


def run_simulation():
    categories = [
        # "Cyberpunk Mechanical Keyboard",
        "scarf wool", "leather wallet", "sunglasses polarized",
        "iphone 17 case",
        "bluetooth speaker waterproof", "RAZER noise cancelling headphones",
        "smart watch samsung", "hiking shoes nike",
    ]
    
    print(f"Starting concurrent generation for {len(categories)} categories (max 5 parallel)...\n")
    
    total = 0
    with ThreadPoolExecutor(max_workers=5) as executor:
        # Submit all category tasks
        future_to_category = {
            executor.submit(process_category, cat, 10): cat 
            for cat in categories
        }
        
        # Process results as they complete
        for future in as_completed(future_to_category):
            category = future_to_category[future]
            try:
                count = future.result()
                total += count
                print(f"Completed '{category}': {count} products\n")
            except Exception as e:
                print(f"Failed '{category}': {e}\n")
    
    print(f"SYNTHETIC HARVEST COMPLETE. Added {total} items total.")

if __name__ == "__main__":
    run_simulation()
