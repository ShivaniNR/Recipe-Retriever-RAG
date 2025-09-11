"""
One-time setup script to preprocess data and create embeddings
Run this once before using the Streamlit app
"""
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_preprocessing import DataPipeline
from src.embeddings import create_recipe_embeddings_simple

def main():
    print("🚀 Starting recipe data setup...")

    file_path = Path("vectorstore/index.faiss")

    if not file_path.exists():
        # Step 1: Preprocess raw data
        print("📊 Step 1: Preprocessing data...")
        pipeline = DataPipeline("data/raw/Food.com-recipes.csv", chunk_size=2000)
        raw_df = pipeline.load_data_chunked()
        processed_df = pipeline.preprocess_dataset_chunked()
        pipeline.save_processed_data(processed_df, "data/processed/processed_recipes_optimized.csv")
        
        # Step 2: Create embeddings
        print("🧠 Step 2: Creating embeddings...")
        generator = create_recipe_embeddings_simple(
            "data/processed/processed_recipes_optimized.csv", 
            "data/vectorstore"
        )
    
    print("✅ Setup complete! You can now run the Streamlit app.")

if __name__ == "__main__":
    main()