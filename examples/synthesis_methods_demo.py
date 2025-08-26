"""
Demonstration of different synthesis methods in SynthKit
"""

from synthkit import SynthKit
import pandas as pd
import numpy as np
import time

def create_sample_data():
    """Generate sample data on-the-fly for demonstration"""
    np.random.seed(42)  # For reproducible sample data
    
    n_records = 100
    
    names = ['John Smith', 'Jane Doe', 'Michael Johnson', 'Sarah Wilson', 'David Brown', 
             'Lisa Garcia', 'Robert Miller', 'Emily Davis', 'James Rodriguez', 'Ashley Martinez']
    states = ['CA', 'NY', 'TX', 'FL', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI']
    
    data = []
    for i in range(n_records):
        record = {
            'id': i + 1,
            'name': np.random.choice(names),
            'dob': pd.date_range('1960-01-01', '2000-12-31', periods=n_records)[i].strftime('%Y-%m-%d'),
            'income': np.random.randint(30000, 150000),
            'state': np.random.choice(states)
        }
        data.append(record)
    
    return pd.DataFrame(data)

def compare_synthesis_methods():
    """Compare different synthesis methods on the same dataset"""
    
    # Load sample data
    synthkit = SynthKit(seed=42)
    
    print("=== SynthKit Synthesis Methods Demo ===\n")
    
    # Template configurations for different methods
    methods = {
        'gaussian': {
            "target_rows": 100,
            "actions": {
                "id": "drop",
                "name": "anonymize:name", 
                "dob": "synthesize:gaussian",
                "income": "synthesize:gaussian",
                "state": "keep"
            }
        },
        'ctgan': {
            "target_rows": 100,
            "actions": {
                "id": "drop",
                "name": "anonymize:name",
                "dob": "synthesize:ctgan", 
                "income": "synthesize:ctgan",
                "state": "keep"
            }
        },
        'tvae': {
            "target_rows": 100,
            "actions": {
                "id": "drop",
                "name": "anonymize:name",
                "dob": "synthesize:tvae",
                "income": "synthesize:tvae", 
                "state": "keep"
            }
        },
        'copulagan': {
            "target_rows": 100,
            "actions": {
                "id": "drop", 
                "name": "anonymize:name",
                "dob": "synthesize:copulagan",
                "income": "synthesize:copulagan",
                "state": "keep"
            }
        }
    }
    
    # Create sample data instead of using CSV file
    sample_data = create_sample_data()
    
    # Test each method
    for method_name, template in methods.items():
        print(f"--- {method_name.upper()} Method ---")
        
        try:
            start_time = time.time()
            synthetic_data = synthkit.generate(
                data_source=sample_data,
                template=template
            )
            end_time = time.time()
            
            print(f"✓ Generated {len(synthetic_data)} rows")
            print(f"✓ Time taken: {end_time - start_time:.2f} seconds")
            print(f"✓ Sample income values: {synthetic_data['income'].head(3).tolist()}")
            
            # Save output for inspection
            output_file = f"synthetic_{method_name}.csv"
            synthetic_data.to_csv(output_file, index=False)
            print(f"✓ Saved to: {output_file}")
            
        except Exception as e:
            print(f"✗ Failed: {e}")
        
        print()

def method_selection_guide():
    """Print guidance for selecting synthesis methods"""
    
    print("=== Method Selection Guide ===\n")
    
    processor = synthkit.processors.DataProcessor()
    methods = processor.get_supported_synthesis_methods()
    
    print("Choose the right synthesis method for your use case:\n")
    
    for method, description in methods.items():
        print(f"• {method}: {description}")
    
    print("\n=== Recommendations ===")
    print("• Start with 'gaussian' for quick prototyping")
    print("• Use 'ctgan' for production with mixed data types")  
    print("• Try 'tvae' for high-dimensional data")
    print("• Consider 'copulagan' for balanced speed/quality")
    print("• Test multiple methods and compare results")

if __name__ == "__main__":
    compare_synthesis_methods()
    print("\n")
    method_selection_guide()