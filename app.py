import streamlit as st
import os
import sys
from pathlib import Path

# Add the parent directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import your simple embeddings class
from src.embeddings import SimpleRecipeEmbeddings

# Set page config
st.set_page_config(
    page_title="Recipe Search",
    page_icon="🍳",
    layout="centered"
)

# App title
st.title("🍳 Recipe Search")
st.markdown("Find recipes using natural language search")

# Initialize session state
if 'embeddings' not in st.session_state:
    st.session_state.embeddings = None

# Load embeddings once
@st.cache_resource
def load_embeddings():
    """Load the recipe embeddings (cached for performance)"""
    embeddings_path = Path.cwd() / "data/vectorstore"
    try:
        embeddings = SimpleRecipeEmbeddings()
        embeddings.load_vectorstore(str(embeddings_path))
        return embeddings
    except Exception as e:
        st.error(f"Could not load recipe database: {e}")
        return None

# Load embeddings
if st.session_state.embeddings is None:
    with st.spinner("Loading recipe database..."):
        st.session_state.embeddings = load_embeddings()

# Main search interface
if st.session_state.embeddings is not None:
    # Search input
    query = st.text_input(
        "What recipe are you looking for?",
        placeholder="e.g., healthy pasta, chocolate dessert, quick breakfast...",
        help="Describe what you want to cook!"
    )
    
    # Search button
    if st.button("🔍 Search Recipes", type="primary") and query:
        with st.spinner("Searching recipes..."):
            try:
                results = st.session_state.embeddings.search_recipes(query, top_k=5)
                if results:
                    st.success(f"Found {len(results)} recipes!")
                    
                    # Display results
                    for result in results:
                        with st.expander(f"🍽️ {result['name']} (Score: {result['similarity_score']:.3f})", expanded=False):
                            col1, col2 = st.columns([3, 1])
                            
                            with col1:
                                if result['description']:
                                    st.write("**Description:**", result['description'])
                                
                                if result['ingredients']:
                                    st.write("**Ingredients:**")
                                    st.write(result['ingredients'])
                                
                                if result['instructions']:
                                    st.write("**Instructions:**")
                                    st.write(result['instructions'])
                            
                            with col2:
                                st.write("**Details:**")
                                if result['difficulty']:
                                    st.write(f"Difficulty: {result['difficulty']}")
                                if result['time_category']:
                                    st.write(f"Time: {result['time_category']}")
                
                else:
                    st.warning("No recipes found. Try a different search!")
                    
            except Exception as e:
                st.error(f"Search error: {e}")
    
    # Suggestion box
    st.markdown("---")
    st.markdown("### 💡 Try these suggestions:")
    
    suggestions = [
        "chicken recipes",
        "quick pasta dinner", 
        "chocolate dessert",
        "vegetarian soup",
        "easy breakfast ideas",
        "low carb meals"
    ]
    
    # Create suggestion buttons in columns
    cols = st.columns(3)
    for i, suggestion in enumerate(suggestions):
        if cols[i % 3].button(suggestion, key=f"suggestion_{i}"):
            with st.spinner("Searching..."):
                try:
                    results = st.session_state.embeddings.search_recipes(suggestion, top_k=3)
                    
                    if results:
                        st.success(f"Found {len(results)} recipes for '{suggestion}'!")
                        
                        for result in results:
                            with st.expander(f"🍽️ {result['name']} (Score: {result['similarity_score']:.3f})"):
                                col1, col2 = st.columns([3, 1])
                                
                                with col1:
                                    if result['description']:
                                        st.write("**Description:**", result['description'])
                                    
                                    if result['ingredients']:
                                        st.write("**Ingredients:**")
                                        st.write(result['ingredients'])
                                    if result['instructions']:
                                        st.write("**Instructions:**")
                                        st.write(result['instructions'])
                                
                                with col2:
                                    st.write("**Details:**")
                                    if result['difficulty']:
                                        st.write(f"Difficulty: {result['difficulty']}")
                                    if result['time_category']:
                                        st.write(f"Time: {result['time_category']}")
                except Exception as e:
                    st.error(f"Search error: {e}")

else:
    # Show setup instructions if embeddings not loaded
    st.error("⚠️ Recipe database not found!")
    st.markdown("""
    ### Setup Required:
    1. Make sure you have created embeddings using the embedding script
    2. The vectorstore should be saved in `recipe_vectorstore/` directory
    3. Run the embedding creation first:
    
    ```python
    from src.embeddings import create_recipe_embeddings_simple
    generator = create_recipe_embeddings_simple("your_recipes.csv")
    ```
    """)

