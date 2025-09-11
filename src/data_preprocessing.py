import pandas as pd
import numpy as np
from pathlib import Path
import re
import ast
from typing import List, Dict, Any, Optional
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings('ignore')


class DataPipeline:
    def __init__(self, csv_path: str, chunk_size: int = 10000, n_cores: int = None):
        """Initialize the preprocessor with optimization parameters."""
        self.csv_path = csv_path
        self.df = None
        self.chunk_size = chunk_size
        self.n_cores = n_cores or max(1, cpu_count() - 1)
        
        # Pre-compile regex patterns for better performance
        self.hour_pattern = re.compile(r'(\d+)H')
        self.minute_pattern = re.compile(r'(\d+)M')
        self.c_format_pattern = re.compile(r'^c\((.*)\)$')
        
        # Cache for healthy indicators
        self.healthy_indicators = ['healthy', 'low fat', 'low sodium', 'high fiber', 'low cholesterol']
    
    def load_data_chunked(self, sample_fraction: float = None) -> pd.DataFrame:
        """Load data with optional sampling and optimized dtypes."""
        print(f"Loading data from {self.csv_path}...")
        
        #essential_columns
        essential_cols = [
            'RecipeId', 'Name', 'Description', 'CookTime', 'PrepTime', 'TotalTime',
            'RecipeCategory', 'Keywords', 'RecipeIngredientQuantities', 
            'RecipeIngredientParts', 'RecipeInstructions']

        # Define optimal dtypes to reduce memory usage
        dtype_dict = {
            'RecipeId': 'int32'
        }
        
        try:
            # if sample_fraction:
            #     # Load a sample for testing
            #     total_lines = sum(1 for _ in open(self.csv_path)) - 1  # subtract header
            #     sample_size = int(total_lines * sample_fraction)
            #     self.df = pd.read_csv(self.csv_path, nrows=sample_size, dtype=dtype_dict)
            #     print(f"✅ Loaded sample of {len(self.df)} recipes ({sample_fraction*100:.1f}%)")
            # else:
            self.df = pd.read_csv(self.csv_path, dtype=dtype_dict, usecols=essential_cols, nrows=10000)
            print(f"✅ Loaded {len(self.df)} recipes and {len(self.df.columns)} columns")
            
            return self.df
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return pd.DataFrame()
    
    def parse_time_duration_vectorized(self, duration_series: pd.Series) -> pd.Series:
        """Vectorized time parsing using pandas string operations."""
        # Handle null values
        duration_series = duration_series.fillna('')
        
        # Remove PT prefix
        clean_series = duration_series.str.replace('PT', '', regex=False)
        
        # Extract hours and minutes using vectorized operations
        hours = clean_series.str.extract(r'(\d+)H', expand=False).fillna('0').astype(int)
        minutes = clean_series.str.extract(r'(\d+)M', expand=False).fillna('0').astype(int)
        
        return hours * 60 + minutes
    
    # def clean_c_format_vectorized(self, series: pd.Series) -> pd.Series:
    #     """Vectorized cleaning of c-format columns."""
    #     def parse_single_value(value):
    #         if pd.isna(value) or not isinstance(value, str):
    #             return []
            
    #         try:
    #             if value.startswith('c(') and value.endswith(')'):
    #                 content = value[2:-1]
    #                 content = '[' + content + ']'
    #                 parsed = ast.literal_eval(content)
    #                 return [item.strip() for item in parsed if item.strip()]
    #             else:
    #                 return ast.literal_eval(value) if value else []
    #         except:
    #             return [item.strip(' "') for item in value.split(',') if item.strip()]
        
    #     return series.apply(parse_single_value)
    
    def process_chunk(self, chunk_df: pd.DataFrame) -> pd.DataFrame:
        """Process a single chunk of data."""
        print(f"Processing chunk of {len(chunk_df)} rows...")
        
        # Vectorized time parsing
        chunk_df['cook_time_minutes'] = self.parse_time_duration_vectorized(chunk_df['CookTime'])
        chunk_df['prep_time_minutes'] = self.parse_time_duration_vectorized(chunk_df['PrepTime'])
        chunk_df['total_time_minutes'] = self.parse_time_duration_vectorized(chunk_df['TotalTime'])
        
        # Vectorized category and keyword cleaning
        chunk_df['clean_categories'] = self.clean_c_format_vectorized(chunk_df['RecipeCategory'])
        chunk_df['clean_keywords'] = self.clean_c_format_vectorized(chunk_df['Keywords'])
        
        # Combine ingredients (still needs row-wise operation but optimized)
        chunk_df['combined_ingredients'] = chunk_df.apply(
            lambda row: self.combine_ingredients_fast(row['RecipeIngredientQuantities'], row['RecipeIngredientParts']), 
            axis=1
        )
        
        # Clean instructions
        chunk_df['clean_instructions'] = chunk_df['RecipeInstructions'].apply(self.extract_recipe_instructions_fast)
        
        # Vectorized difficulty and time categorization
        chunk_df['difficulty'] = self.categorize_difficulty_vectorized(
            chunk_df['total_time_minutes'], 
            chunk_df['clean_instructions'].str.len()
        )
        chunk_df['time_category'] = self.categorize_by_time_vectorized(chunk_df['total_time_minutes'])
        
        # TODO: Vectorized healthy recipe detection
        # chunk_df['is_healthy'] = self.is_healthy_recipe_vectorized(
        #     chunk_df['clean_keywords'], 
        #     chunk_df['clean_categories']
        # )
        
        # Create searchable text
        chunk_df['searchable_text'] = chunk_df.apply(self.create_searchable_text_fast, axis=1)
        
        return chunk_df
    
    def combine_ingredients_fast(self, quantities, parts):
        """Optimized ingredient combination."""
        if pd.isna(quantities) and pd.isna(parts):
            return ""
        
        try:
            qty_list = self.clean_c_format_column(quantities) if not pd.isna(quantities) else []
            parts_list = self.clean_c_format_column(parts) if not pd.isna(parts) else []
            
            # Use list comprehension for better performance
            combined = [
                f"{qty} {part}".strip() if qty and part else (part or qty)
                for qty, part in zip(qty_list, parts_list)
            ]
            
            # Handle different list lengths
            max_len = max(len(qty_list), len(parts_list))
            if len(combined) < max_len:
                remaining_qty = qty_list[len(combined):] if len(qty_list) > len(combined) else []
                remaining_parts = parts_list[len(combined):] if len(parts_list) > len(combined) else []
                combined.extend(remaining_qty + remaining_parts)
            
            return "; ".join(filter(None, combined))
        except:
            return f"{str(quantities) if not pd.isna(quantities) else ''} {str(parts) if not pd.isna(parts) else ''}".strip()
    
    def extract_recipe_instructions_fast(self, instructions):
        """Fast instruction cleaning."""
        if pd.isna(instructions):
            return ""
        
        if isinstance(instructions, str) and instructions.startswith('c('):
            try:
                instruction_list = self.clean_c_format_column(instructions)
                return " ".join(instruction_list)
            except:
                return str(instructions).strip()
        return str(instructions).strip()
    
    def categorize_difficulty_vectorized(self, time_series: pd.Series, instruction_length_series: pd.Series) -> pd.Series:
        """Vectorized difficulty categorization."""
        conditions = [
            (time_series <= 30) & (instruction_length_series < 500),
            (time_series <= 60) & (instruction_length_series < 1000)
        ]
        choices = ['Easy', 'Medium']
        return pd.Series(np.select(conditions, choices, default='Hard'), index=time_series.index)
    
    def categorize_by_time_vectorized(self, time_series: pd.Series) -> pd.Series:
        """Vectorized time categorization."""
        conditions = [
            time_series == 0,
            time_series <= 15,
            time_series <= 30,
            time_series <= 60
        ]
        choices = ['Unknown', 'Quick (≤15 min)', 'Fast (≤30 min)', 'Medium (≤1 hour)']
        return pd.Series(np.select(conditions, choices, default='Long (>1 hour)'), index=time_series.index)
    
    def is_healthy_recipe_vectorized(self, keywords_series: pd.Series, categories_series: pd.Series) -> pd.Series:
        """Vectorized healthy recipe detection."""
        def check_healthy(keywords, categories):
            if not keywords and not categories:
                return False
            all_text = ' '.join((keywords or []) + (categories or [])).lower()
            return any(indicator in all_text for indicator in self.healthy_indicators)
        
        return pd.Series([
            check_healthy(kw, cat) for kw, cat in zip(keywords_series, categories_series)
        ], index=keywords_series.index)
    
    def create_searchable_text_fast(self, row):
        """Optimized searchable text creation."""
        components = []
        
        if not pd.isna(row['Name']):
            components.append(f"Recipe: {row['Name']}")
        if not pd.isna(row['Description']):
            components.append(f"Description: {row['Description']}")
        
        # Use cached data
        if row['clean_categories']:
            components.append(f"Categories: {', '.join(row['clean_categories'])}")
        if row['clean_keywords']:
            components.append(f"Keywords: {', '.join(row['clean_keywords'])}")
        if row['combined_ingredients']:
            components.append(f"Ingredients: {row['combined_ingredients']}")
        if row['clean_instructions']:
            instructions_preview = row['clean_instructions'][:200]
            if len(row['clean_instructions']) > 200:
                instructions_preview += "..."
            components.append(f"Instructions: {instructions_preview}")
        
        return " | ".join(components)
    
    def preprocess_dataset_chunked(self) -> pd.DataFrame:
        """Main preprocessing with chunked processing."""
        print("Starting optimized preprocessing...")
        
        total_rows = len(self.df)
        chunks = [self.df[i:i + self.chunk_size] for i in range(0, total_rows, self.chunk_size)]
        
        print(f"Processing {len(chunks)} chunks of ~{self.chunk_size} rows each...")
        
        # Process chunks sequentially (can be parallelized further)
        processed_chunks = []
        for i, chunk in enumerate(chunks, 1):
            print(f"Processing chunk {i}/{len(chunks)}")
            processed_chunk = self.process_chunk(chunk)
            processed_chunks.append(processed_chunk)
        
        # Combine all chunks
        df_processed = pd.concat(processed_chunks, ignore_index=True)
        
        #TODO: Add these columns later
        # Handle numerical columns with vectorized operations
        #print("Processing numerical columns...")
        # numerical_cols = ['AggregatedRating', 'ReviewCount', 'Calories', 'FatContent', 
        #                  'SaturatedFatContent', 'CholesterolContent', 'SodiumContent', 
        #                  'CarbohydrateContent', 'FiberContent', 'SugarContent', 'ProteinContent']
        
        # for col in numerical_cols:
        #     df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)
        
        print(f"Preprocessing complete! Processed {len(df_processed)} recipes")
        return df_processed
    
    def preprocess_dataset_parallel(self) -> pd.DataFrame:
        """Parallel processing version (advanced option)."""
        print("Starting parallel preprocessing...")
        
        total_rows = len(self.df)
        chunks = [self.df[i:i + self.chunk_size] for i in range(0, total_rows, self.chunk_size)]
        
        print(f"Processing {len(chunks)} chunks using {self.n_cores} cores...")
        
        # Note: This requires careful handling of the class methods
        # For simplicity, using sequential processing in this example
        processed_chunks = []
        for i, chunk in enumerate(chunks, 1):
            print(f"Processing chunk {i}/{len(chunks)}")
            processed_chunk = self.process_chunk(chunk)
            processed_chunks.append(processed_chunk)
        
        df_processed = pd.concat(processed_chunks, ignore_index=True)
        
        # Handle numerical columns
        numerical_cols = ['AggregatedRating', 'ReviewCount', 'Calories', 'FatContent', 
                         'SaturatedFatContent', 'CholesterolContent', 'SodiumContent', 
                         'CarbohydrateContent', 'FiberContent', 'SugarContent', 'ProteinContent']
        
        for col in numerical_cols:
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0)
        
        print(f"Parallel preprocessing complete! Processed {len(df_processed)} recipes")
        return df_processed
    
    # Keep the original methods for compatibility
    def clean_c_format_column(self, value: str) -> List[str]:
        """Simple function to clean c(...) format strings."""
        if pd.isna(value) or not isinstance(value, str):
            return []
        
        value = value.strip()
        
        # Remove c( and ) if present
        if value.startswith('c(') and value.endswith(')'):
            content = value[2:-1].strip()
        else:
            content = value
        
        # Handle empty content
        if not content:
            return []
        
        # Split by comma and clean each item
        if ',' in content:
            items = [item.strip().strip('"\'') for item in content.split(',')]
            return [item for item in items if item]  # Remove empty items
        else:
            # Single item
            cleaned = content.strip().strip('"\'')
            return [cleaned] if cleaned else []
    
    def clean_c_format_vectorized(self,series):
        """Vectorized version of c-format cleaning."""
        return series.apply(self.clean_c_format_column)

    def save_processed_data(self, df_processed: pd.DataFrame, output_path: str):
        """Save with memory optimization."""
        print("Saving processed data...")
        
        columns_to_keep = [
            'RecipeId', 'Name', 'Description',
            'cook_time_minutes', 'prep_time_minutes', 'total_time_minutes',
            'clean_categories', 'clean_keywords', 'combined_ingredients', 
            'clean_instructions', 'searchable_text', 'difficulty', 'time_category'
        ]
        
        df_final = df_processed[columns_to_keep].copy()
        
        # Save in chunks to avoid memory issues
        df_final.to_csv(output_path, index=False)
        print(f"Processed data saved to {output_path}")
        
        # Save sample
        sample_path = output_path.replace('.csv', '_sample.csv')
        df_final.head(1000).to_csv(sample_path, index=False)
        print(f"Sample data (1000 rows) saved to {sample_path}")
        
        return df_final


if __name__ == "__main__":
    # Example usage with different optimization strategies
    
    # Strategy 1: Work with a sample first
    # print("=== STRATEGY 1: SAMPLE PROCESSING ===")
    # preprocessor = OptimizedDataPipeline("data/raw/Food.com-recipes.csv", chunk_size=5000)
    # sample_df = preprocessor.load_data_chunked(sample_fraction=0.1)  # 10% sample
    # processed_sample = preprocessor.preprocess_dataset_chunked()
    
    # Strategy 2: Full processing with optimizations
    print("=== STRATEGY 2: FULL OPTIMIZED PROCESSING ===")
    preprocessor_full = DataPipeline("data/raw/Food.com-recipes.csv", chunk_size=2000)
    full_df = preprocessor_full.load_data_chunked()
    processed_full = preprocessor_full.preprocess_dataset_chunked()
    final_df = preprocessor_full.save_processed_data(processed_full, "data/processed/processed_recipes_optimized.csv")