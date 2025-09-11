import pandas as pd
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

# LangChain imports
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document


class SimpleRecipeEmbeddings:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Simple recipe embedding generator using LangChain + FAISS.
        
        Args:
            model_name: Sentence transformer model name
        """
        print(f"🤖 Loading embedding model: {model_name}")
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.vectorstore = None
        self.model_name = model_name
        print("✅ Model loaded successfully!")
    
    def load_and_prepare_data(self, csv_path: str, text_column: str = 'searchable_text') -> List[Document]:
        """
        Load CSV and prepare documents for embedding.
        
        Args:
            csv_path: Path to preprocessed CSV file
            text_column: Column containing searchable text
            
        Returns:
            List of LangChain Document objects
        """
        print(f"📖 Loading data from {csv_path}")
        df = pd.read_csv(csv_path, nrows=10000)
        
        # Remove rows with empty searchable text
        original_count = len(df)
        df = df.dropna(subset=[text_column])
        df = df[df[text_column].str.strip() != '']
        
        print(f"📊 Loaded {len(df)} recipes (filtered out {original_count - len(df)} empty entries)")
        
        # Convert to LangChain Documents
        documents = []
        for _, row in df.iterrows():
            # Create document with text content
            doc = Document(
                page_content=row[text_column],
                metadata={
                    'recipe_id': int(row.get('RecipeId', 0)),
                    'name': str(row.get('Name', '')),
                    'description': str(row.get('Description', ''))[:200],  # Truncate for metadata
                    'categories': row.get('clean_categories', []),
                    'keywords': row.get('clean_keywords', []),
                    'difficulty': str(row.get('difficulty', '')),
                    'time_category': str(row.get('time_category', '')),
                    'total_time_minutes': int(row.get('total_time_minutes', 0)),
                    'instructions': str(row.get('clean_instructions', '')),
                    # 'is_healthy': bool(row.get('is_healthy', False)),
                    # 'rating': float(row.get('AggregatedRating', 0.0)),
                    # 'calories': int(row.get('Calories', 0)),
                    'ingredients': str(row.get('combined_ingredients', ''))[:300]  # Truncate for metadata
                }
            )
            documents.append(doc)
        
        print(f"✅ Prepared {len(documents)} documents for embedding")
        return documents
    
    def create_vectorstore(self, documents: List[Document], batch_size: int = 2000) -> FAISS:
        """
        Create FAISS vectorstore from documents.
        
        Args:
            documents: List of Document objects
            batch_size: Batch size for processing
            
        Returns:
            FAISS vectorstore
        """
        print(f"🔄 Creating embeddings for {len(documents)} recipes...")
        print(f"📦 Processing in batches of {batch_size}")
        
        start_time = time.time()
        
        # LangChain handles batching automatically!
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        
        total_time = time.time() - start_time
        recipes_per_second = len(documents) / total_time
        
        print(f"✅ Vectorstore created successfully!")
        print(f"⏱️  Total time: {total_time:.2f} seconds")
        print(f"🚀 Speed: {recipes_per_second:.2f} recipes/second")
        
        return self.vectorstore
    
    def save_vectorstore(self, save_path: str = "recipe_vectorstore"):
        """
        Save the vectorstore to disk.
        
        Args:
            save_path: Directory path to save vectorstore
        """
        if self.vectorstore is None:
            raise ValueError("❌ No vectorstore to save. Create one first!")
        
        print(f"💾 Saving vectorstore to {save_path}")
        
        # Create directory if it doesn't exist
        Path(save_path).mkdir(exist_ok=True)
        
        # Save vectorstore (LangChain handles all the complexity)
        self.vectorstore.save_local(save_path)
        
        print(f"✅ Vectorstore saved to {save_path}")
        return save_path
    
    def load_vectorstore(self, load_path: str = "vectorstore"):
        """
        Load existing vectorstore from disk.
        
        Args:
            load_path: Directory path to load vectorstore from
        """
        print(f"📥 Loading vectorstore from {load_path}")
        
        if not Path(load_path).exists():
            raise FileNotFoundError(f"❌ Vectorstore not found at {load_path}")
        
        # Load vectorstore
        self.vectorstore = FAISS.load_local(
            load_path, 
            self.embeddings,
            allow_dangerous_deserialization=True  # Required for loading pickled metadata
        )
        
        print(f"✅ Vectorstore loaded successfully!")
        print(f"📊 Total recipes: {self.vectorstore.index.ntotal}")
        
    def search_recipes(self, query: str, top_k: int = 5, filter_dict: Optional[Dict] = None) -> List[Dict]:
        """
        Search for similar recipes.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filter_dict: Optional metadata filters (e.g., {'difficulty': 'Easy'})
            
        Returns:
            List of recipe results with metadata and scores
        """
        if self.vectorstore is None:
            raise ValueError("❌ No vectorstore loaded. Create or load one first!")
        
        print(f"🔍 Searching for: '{query}'")
        
        # Perform similarity search with scores
        results = self.vectorstore.similarity_search_with_score(
            query=query,
            k=top_k,
            filter=filter_dict
        )
        
        # Format results
        formatted_results = []
        for i, (doc, score) in enumerate(results):
            result = {
                'rank': i + 1,
                'similarity_score': float(score),
                'name': doc.metadata.get('name', 'Unknown'),
                'description': doc.metadata.get('description', ''),
                'difficulty': doc.metadata.get('difficulty', ''),
                'time_category': doc.metadata.get('time_category', ''),
                'instructions': doc.metadata.get('instructions', ''),
                # 'is_healthy': doc.metadata.get('is_healthy', False),
                # 'rating': doc.metadata.get('rating', 0.0),
                # 'calories': doc.metadata.get('calories', 0),
                'ingredients': doc.metadata.get('ingredients', ''),
                'recipe_id': doc.metadata.get('recipe_id', 0),
                'content_preview': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            }
            formatted_results.append(result)
        
        return formatted_results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get vectorstore statistics."""
        if self.vectorstore is None:
            return {"error": "No vectorstore loaded"}
        
        return {
            "total_recipes": self.vectorstore.index.ntotal,
            "embedding_dimension": self.vectorstore.index.d,
            "model_name": self.model_name,
            "vectorstore_type": "FAISS"
        }


def create_recipe_embeddings_simple(csv_path: str, output_dir: str = "recipe_vectorstore") -> SimpleRecipeEmbeddings:
    """
    One-function solution to create recipe embeddings.
    
    Args:
        csv_path: Path to preprocessed recipe CSV
        output_dir: Directory to save vectorstore
        
    Returns:
        SimpleRecipeEmbeddings instance with loaded vectorstore
    """
    print("🚀 Starting simple recipe embedding creation...")
    
    # Create embedding generator
    generator = SimpleRecipeEmbeddings()
    
    # Load and prepare data
    documents = generator.load_and_prepare_data(csv_path)
    
    # Create vectorstore
    vectorstore = generator.create_vectorstore(documents)
    
    # Save to disk
    generator.save_vectorstore(output_dir)
    
    print(f"🎉 Recipe embeddings created and saved to {output_dir}")
    
    return generator


def search_recipes_simple(vectorstore_path: str, query: str, top_k: int = 3):
    """
    Simple function to search recipes.
    
    Args:
        vectorstore_path: Path to saved vectorstore
        query: Search query
        top_k: Number of results
    """
    # Load vectorstore
    generator = SimpleRecipeEmbeddings()
    generator.load_vectorstore(vectorstore_path)
    
    # Search
    results = generator.search_recipes(query, top_k)
    
    # Display results
    print(f"\n🔍 Search results for: '{query}'\n")
    for result in results:
        print(f"{result['rank']}. {result['name']}")
        print(f"   Score: {result['similarity_score']:.3f} | {result['difficulty']} | {result['time_category']}")
        print(f"   {result['description']}")
        print()
    
    return results


if __name__ == "__main__":
    # Simple usage example
    csv_file = "data/processed/processed_recipes_optimized.csv"
    vectorstore_dir = "embeddings"
    
    try:
        # Create embeddings
        print("=" * 50)
        print("CREATING RECIPE EMBEDDINGS")
        print("=" * 50)
        
        generator = create_recipe_embeddings_simple(csv_file, vectorstore_dir)
        
        # Test searches
        print("\n" + "=" * 50)
        print("TESTING SEARCH FUNCTIONALITY")
        print("=" * 50)
        
        test_queries = [
            "healthy chicken recipes",
            "quick pasta dinner",
            "chocolate dessert",
            "vegetarian soup"
        ]
        
        for query in test_queries:
            search_recipes_simple(vectorstore_dir, query, top_k=2)
            print("-" * 30)
        
        # Show stats
        stats = generator.get_stats()
        print("\n📊 VECTORSTORE STATISTICS:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
            
    except FileNotFoundError:
        print(f"❌ CSV file not found: {csv_file}")
        print("Please make sure your preprocessed CSV exists at the specified path.")
    except Exception as e:
        print(f"❌ Error: {e}")