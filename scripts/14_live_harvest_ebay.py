import asyncio
import json
import uuid
import boto3
from crawl4ai import AsyncWebCrawler
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

# --- CONFIG ---
QDRANT_URL = "http://localhost:6333" 
COLLECTION_NAME = "nora_products_full"
BEDROCK_MODEL = "amazon.titan-embed-text-v2:0"

client = QdrantClient(url=QDRANT_URL)
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

async def scrape_ebay_browser(query, page=1):
    print(f"🕵️  Browsing eBay for: '{query}' (Page {page})...")
    url = f"https://www.ebay.com/sch/i.html?_nkw={query.replace(' ', '+')}&_ipg=240&_pgn={page}"
    
    async with AsyncWebCrawler(verbose=True) as crawler:
        # Magic is here: 'bypass_cache' forces a fresh browser hit
        result = await crawler.arun(url=url, bypass_cache=True)
        
        if not result.success:
            print(f"   ❌ Browser Blocked/Failed: {result.error_message}")
            return []

        # Parse HTML manually (Faster than asking LLM to extract)
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(result.html, 'html.parser')
        
        items = []
        for card in soup.select(".s-item"):
            try:
                title_el = card.select_one(".s-item__title")
                price_el = card.select_one(".s-item__price")
                link_el = card.select_one(".s-item__link")
                img_el = card.select_one(".s-item__image-img")
                
                if not title_el or "Shop on eBay" in title_el.text: continue
                
                # Price cleaning logic
                price_str = price_el.text.strip().replace("$", "").replace(",", "").split(" ")[0]
                if "to" in price_str: price_str = price_str.split("to")[0].strip()
                try: price = float(price_str)
                except: price = 0.0
                
                items.append({
                    "title": title_el.text.strip(),
                    "price": price,
                    "productURL": link_el['href'],
                    "imageURL": img_el['src'] if img_el else "",
                    "category": query,
                    "source": "ebay_live_browser"
                })
            except: continue
            
        print(f"   ✅ Found {len(items)} items.")
        return items

def embed_and_upsert(products):
    """(Synchronous Embed & Upsert - same as before)"""
    if not products: return
    print(f"   ⚡ Embedding {len(products)} vectors...")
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
        print(f"   🚀 Upserted {len(points)} items.")

async def main():
    keywords = [
        "scarf wool", "leather wallet", "sunglasses polarized",
        "mechanical keyboard", "iphone 17 case",
        "bluetooth speaker waterproof", "noise cancelling headphones",
        "smart watch samsung", "running shoes nike",
        "yoga mat thick", "camping tent 4 person",
        "coffee maker programmable", "macbook pro",
        "dslr camera", "gaming chair ergonomic",
        "gaming laptop", "swiss army knife",
        "computer monitor 27 inch", "coffee mug ceramic",
    ]
    
    for kw in keywords:
        # Just page 1 for test (Loop later if successful)
        products = await scrape_ebay_browser(kw, 1)
        embed_and_upsert(products)
        await asyncio.sleep(2) 

if __name__ == "__main__":
    asyncio.run(main())
