"""Process Amazon dataset and generate embeddings - RESUMABLE"""
import pandas as pd
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.embeddings.bedrock_embedder import BedrockEmbedder
from src.database.qdrant_client import ProductVectorDB


def load_dataset(limit: int = None):
    """Load Amazon products dataset"""
    data_dir = Path("data/raw")
    
    csv_files = list(data_dir.glob("*.csv"))
    if not csv_files:
        print("No CSV files found. Run download script first.")
        return None
    
    csv_file = max(csv_files, key=lambda f: f.stat().st_size)
    print(f"Loading {csv_file.name}...")
    
    if limit:
        df = pd.read_csv(csv_file, nrows=limit)
        print(f"Loaded {len(df):,} products (limited to {limit:,})")
    else:
        df = pd.read_csv(csv_file)
        print(f"Loaded {len(df):,} products")
    
    return df


def clean_data(df):
    """Clean and prepare data"""
    print("\nCleaning data...")
    
    # Drop rows with missing titles and create a copy
    df = df.dropna(subset=['title']).copy()
    
    # Fill missing descriptions with empty string
    if 'description' in df.columns:
        df['description'] = df['description'].fillna('')
    else:
        df['description'] = ''
    
    products = df.to_dict('records')
    
    print(f"Cleaned {len(products):,} products")
    return products


def load_existing_embeddings(embeddings_file):
    """Load previously generated embeddings"""
    if embeddings_file.exists():
        print(f"Found existing embeddings: {embeddings_file}")
        with open(embeddings_file, 'r') as f:
            embeddings = json.load(f)
        print(f"Loaded {len(embeddings):,} existing embeddings")
        return embeddings
    return []


def save_embeddings_incrementally(embeddings, embeddings_file):
    """Save embeddings to file"""
    with open(embeddings_file, 'w') as f:
        json.dump(embeddings, f)
    print(f" Saved {len(embeddings):,} embeddings to {embeddings_file}")


def main(limit: int = 10000, resume: bool = True):
    """Main processing pipeline - RESUMABLE"""
      
    # 1. Load data
    df = load_dataset(limit=limit)
    if df is None:
        return
    
    print(f"\nDataset columns: {list(df.columns)}")
    products = clean_data(df)
    
    # 2. Check for existing embeddings (RESUME)
    embeddings_dir = Path("data/embeddings")
    embeddings_dir.mkdir(exist_ok=True)
    
    embeddings_file = embeddings_dir / f"embeddings_{len(products)}.json"
    
    if resume:
        existing_embeddings = load_existing_embeddings(embeddings_file)
        
        if existing_embeddings:
            already_processed = {e['id'] for e in existing_embeddings}
            products_to_process = [
                p for i, p in enumerate(products)
                if (p.get('asin') or p.get('id') or f"prod_{i}") not in already_processed
            ]
            
            if not products_to_process:
                print("All products already have embeddings!")
                embeddings = existing_embeddings
            else:
                print(f"\nResuming: {len(products_to_process):,} products remaining")
                
                # Generate only missing embeddings
                embedder = BedrockEmbedder(embedding_dimension=1024)
                new_embeddings = embedder.generate_embeddings_batch(
                    products_to_process, 
                    max_workers=50  # ✓ Fixed: was max_concurrent
                )
                
                # Combine with existing
                embeddings = existing_embeddings + new_embeddings
                save_embeddings_incrementally(embeddings, embeddings_file)
        else:
            # No existing embeddings - start fresh
            print("\nGenerating embeddings with Bedrock Nova...")
            embedder = BedrockEmbedder(embedding_dimension=1024)
            embeddings = embedder.generate_embeddings_batch(products, max_workers=50)  # ✓ Fixed
            save_embeddings_incrementally(embeddings, embeddings_file)
    else:
        # Force regenerate all
        print("\nGenerating ALL embeddings (resume=False)...")
        embedder = BedrockEmbedder(embedding_dimension=1024)
        embeddings = embedder.generate_embeddings_batch(products, max_workers=100)
        save_embeddings_incrementally(embeddings, embeddings_file)
    
    if not embeddings:
        print("No embeddings generated")
        return
    
    # 3. Upload to Qdrant (SAFE - uses upsert)
    print("\nUploading to Qdrant...")
    db = ProductVectorDB()
    db.create_collection(vector_size=1024)
    
    # Upload in batches of 1000
    batch_size = 1000
    total_uploaded = 0
    
    for i in range(0, len(embeddings), batch_size):
        batch = embeddings[i:i+batch_size]
        uploaded = db.upload_batch(batch)
        total_uploaded += uploaded
        print(f"Progress: {total_uploaded}/{len(embeddings)}")
    
    # 4. Verify
    info = db.get_collection_info()
    print(f"Total products processed: {len(products):,}")
    print(f"Embeddings generated: {len(embeddings):,}")
    print(f"Uploaded to Qdrant: {total_uploaded:,}")
    print(f"Collection info: {info}")
    print(f"\nEmbeddings saved to: {embeddings_file}")
    print("You can safely Ctrl+C and resume anytime!")


if __name__ == "__main__":
    # Process full 1.4M dataset
    main(limit=None, resume=True)
