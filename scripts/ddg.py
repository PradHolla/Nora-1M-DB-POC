from ddgs import DDGS
import json

def test_search(query):
    print(f"Searching DDG (v3) for: '{query}'...")
    items = []
    
    try:
        with DDGS() as ddgs:
            # Pass query as FIRST POSITIONAL argument
            results = ddgs.text(f"{query} buy online", region='us-en', max_results=10)
            
            for r in results:
                items.append({
                    "title": r.get('title'),
                    "link": r.get('href'),
                    "snippet": r.get('body')[:60] + "..."
                })

    except Exception as e:
        print(f"Error: {e}")
        return

    print(f" Found {len(items)} items:\n")
    print(json.dumps(items, indent=2))

if __name__ == "__main__":
    test_search("gaming mouse")
