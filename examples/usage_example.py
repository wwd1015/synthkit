"""
Example usage of SynthKit for generating synthetic data
"""

from synthkit import SynthKit
import pandas as pd
import numpy as np

def create_sample_data():
    """Generate sample data on-the-fly for demonstration"""
    np.random.seed(42)  # For reproducible sample data
    
    # Create realistic sample dataset
    n_records = 50
    
    first_names = ['John', 'Jane', 'Michael', 'Sarah', 'David', 'Lisa', 'Robert', 'Emily', 
                   'James', 'Ashley', 'Daniel', 'Jessica', 'Christopher', 'Amanda', 'Matthew']
    last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 
                  'Davis', 'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez']
    departments = ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance', 'Operations']
    
    data = []
    for i in range(n_records):
        first_name = np.random.choice(first_names)
        last_name = np.random.choice(last_names)
        
        record = {
            'id': i + 1,
            'name': f"{first_name} {last_name}",
            'email': f"{first_name.lower()}.{last_name.lower()}@company.com",
            'phone': f"555-{np.random.randint(100, 999)}-{np.random.randint(1000, 9999)}",
            'age': np.random.randint(22, 65),
            'salary': np.random.randint(40000, 120000),
            'department': np.random.choice(departments),
            'years_experience': np.random.randint(0, 20),
            'performance_score': np.random.uniform(3.0, 5.0),
            'active': np.random.choice([True, False], p=[0.9, 0.1])
        }
        data.append(record)
    
    return pd.DataFrame(data)

def main():
    # Create sample data (no external files needed)
    print("=== Creating Sample Data ===")
    sample_data = create_sample_data()
    print(f"Created sample dataset with {len(sample_data)} records and {len(sample_data.columns)} columns")
    print(sample_data.head())
    
    # Initialize SynthKit with a seed for reproducibility
    synthkit = SynthKit(seed=42)
    
    # Example 1: Generate synthetic data with anonymization and synthesis
    print("\n=== Example 1: Mixed Actions ===")
    template_mixed = {
        "target_rows": 100,
        "actions": {
            "id": "drop",                    # Remove ID column
            "name": "anonymize:name",        # Replace with fake names
            "email": "anonymize:email",      # Replace with fake emails
            "phone": "anonymize:phone",      # Replace with fake phones
            "age": "synthesize:gaussian",    # Model age distribution
            "salary": "synthesize:ctgan",    # Use deep learning for salary
            "department": "keep",            # Keep original departments
            "years_experience": "synthesize:gaussian",  # Model experience
            "performance_score": "synthesize:gaussian", # Model scores
            "active": "keep"                 # Keep active status
        }
    }
    
    synthetic_data = synthkit.generate(
        data_source=sample_data,
        template=template_mixed
    )
    print(f"Generated {len(synthetic_data)} synthetic records")
    print(synthetic_data.head())
    
    # Example 2: Privacy-focused template (heavy anonymization)
    print("\n=== Example 2: Privacy-Focused Generation ===")
    template_privacy = {
        "target_rows": 50,
        "actions": {
            "id": "drop",
            "name": "anonymize:name",
            "email": "anonymize:email", 
            "phone": "anonymize:phone",
            "age": "anonymize:date",         # Anonymize instead of synthesize
            "salary": "anonymize:word",      # Replace with random words
            "department": "anonymize:company", # Replace with fake companies
            "years_experience": "drop",      # Remove sensitive experience data
            "performance_score": "drop",     # Remove performance data
            "active": "anonymize:word"       # Anonymize status
        }
    }
    
    privacy_data = synthkit.generate(
        data_source=sample_data,
        template=template_privacy
    )
    print(f"Generated {len(privacy_data)} privacy-focused records")
    print(privacy_data.head())
    
    # Example 3: Statistical synthesis only
    print("\n=== Example 3: Statistical Synthesis ===")
    template_statistical = {
        "target_rows": 200,  # Generate more data than original
        "actions": {
            "id": "drop",
            "name": "drop",                  # Remove identifiers
            "email": "drop",
            "phone": "drop", 
            "age": "synthesize:gaussian",    # Statistical modeling
            "salary": "synthesize:gaussian",
            "department": "synthesize:gaussian",  # Even categorical data
            "years_experience": "synthesize:gaussian",
            "performance_score": "synthesize:gaussian",
            "active": "synthesize:gaussian"
        }
    }
    
    statistical_data = synthkit.generate(
        data_source=sample_data,
        template=template_statistical
    )
    print(f"Generated {len(statistical_data)} statistically modeled records")
    print(statistical_data.head())
    print(f"Original salary range: ${sample_data['salary'].min():,} - ${sample_data['salary'].max():,}")
    print(f"Synthetic salary range: ${statistical_data['salary'].min():,.0f} - ${statistical_data['salary'].max():,.0f}")
    
    # Example 4: Create and inspect templates
    print("\n=== Example 4: Template Creation ===")
    template = synthkit.create_template(sample_data, target_rows=1000)
    print(f"Auto-generated template with {len(template.actions)} columns:")
    for col, action in template.actions.items():
        print(f"  {col}: {action}")
    
    # Example 5: Data analysis and column information
    print("\n=== Example 5: Data Analysis ===")
    column_info = synthkit.get_column_info(sample_data)
    print("Column Analysis:")
    print(column_info[['column', 'dtype', 'unique_values', 'null_count']].to_string(index=False))
    
    # Example 6: Different synthesis methods comparison
    print("\n=== Example 6: Synthesis Methods Comparison ===")
    methods = ['gaussian', 'ctgan', 'tvae']
    
    for method in methods:
        try:
            template_method = {
                "target_rows": 20,  # Small for demo
                "actions": {
                    "age": f"synthesize:{method}",
                    "salary": f"synthesize:{method}",
                    "performance_score": f"synthesize:{method}",
                    "name": "anonymize:name"  # Always anonymize names
                }
            }
            
            result = synthkit.generate(sample_data, template_method)
            print(f"{method.upper()}: Generated {len(result)} records")
            print(f"  Sample ages: {result['age'].head(3).tolist()}")
            print(f"  Sample salaries: {result['salary'].head(3).tolist()}")
            
        except Exception as e:
            print(f"{method.upper()}: Failed - {str(e)[:100]}...")
    
    print("\n=== Examples Complete ===")
    print("All examples used dynamically generated data - no external files required!")

if __name__ == "__main__":
    main()