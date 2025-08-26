"""
Example showing how to handle large datasets with many columns efficiently
"""

from synthkit import SynthKit
import pandas as pd
import numpy as np

def create_large_dataset():
    """Generate a dataset with many columns to demonstrate bulk operations"""
    np.random.seed(42)
    n_records = 100
    
    # Customer data
    data = {
        # ID columns (should be dropped)
        'customer_id': range(1, n_records + 1),
        'account_id': [f"ACC{i:06d}" for i in range(1, n_records + 1)],
        'transaction_id': [f"TXN{i:08d}" for i in range(1, n_records + 1)],
        
        # Personal information (should be anonymized)
        'first_name': [f"FirstName{i}" for i in range(n_records)],
        'last_name': [f"LastName{i}" for i in range(n_records)],
        'full_name': [f"Full Name {i}" for i in range(n_records)],
        'email_address': [f"user{i}@company.com" for i in range(n_records)],
        'phone_number': [f"555-{np.random.randint(100,999)}-{np.random.randint(1000,9999)}" for _ in range(n_records)],
        'home_address': [f"{np.random.randint(100,9999)} Main St" for _ in range(n_records)],
        'billing_address': [f"{np.random.randint(100,9999)} Billing Ave" for _ in range(n_records)],
        'social_security_number': [f"{np.random.randint(100,999)}-{np.random.randint(10,99)}-{np.random.randint(1000,9999)}" for _ in range(n_records)],
        
        # Numeric data (good for synthesis)
        'age': np.random.randint(18, 80, n_records),
        'annual_income': np.random.randint(30000, 150000, n_records),
        'credit_score': np.random.randint(300, 850, n_records),
        'account_balance': np.random.uniform(-1000, 50000, n_records),
        'monthly_spending': np.random.uniform(500, 5000, n_records),
        
        # Categorical data (can be kept or synthesized)
        'state': np.random.choice(['CA', 'NY', 'TX', 'FL', 'IL'], n_records),
        'city': np.random.choice(['Los Angeles', 'New York', 'Houston', 'Miami', 'Chicago'], n_records),
        'job_category': np.random.choice(['Engineer', 'Manager', 'Analyst', 'Sales', 'Support'], n_records),
        'education_level': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_records),
        
        # Additional columns to demonstrate bulk handling
        'user_preference_1': np.random.choice(['A', 'B', 'C'], n_records),
        'user_preference_2': np.random.choice(['X', 'Y', 'Z'], n_records),
        'user_setting_theme': np.random.choice(['dark', 'light'], n_records),
        'user_setting_language': np.random.choice(['en', 'es', 'fr'], n_records),
    }
    
    return pd.DataFrame(data)

def demonstrate_basic_approach():
    """Show the basic approach - defining every column manually"""
    print("=== 1. Basic Approach: Manual Column Definition ===")
    
    df = create_large_dataset()
    synthkit = SynthKit(seed=42)
    
    print(f"Dataset has {len(df.columns)} columns:")
    print(df.columns.tolist())
    
    # Manual template - would be tedious for large datasets!
    manual_template = {
        "target_rows": 50,
        "actions": {
            # Manually define each column... this gets tedious!
            "customer_id": "drop",
            "account_id": "drop", 
            "first_name": "anonymize:first_name",
            "last_name": "anonymize:last_name",
            "email_address": "anonymize:email",
            "age": "synthesize:gaussian",
            "annual_income": "synthesize:gaussian",
            "state": "keep",
            # ... many more columns would need to be defined
        }
    }
    
    result = synthkit.generate(df, manual_template)
    print(f"Generated {len(result)} rows with manual template")
    print("Columns in result:", result.columns.tolist())

def demonstrate_default_action():
    """Show using default_action for undefined columns"""
    print("\n=== 2. Using default_action for Undefined Columns ===")
    
    df = create_large_dataset()
    synthkit = SynthKit(seed=42)
    
    # Only define actions for specific columns, let default handle the rest
    smart_template = {
        "target_rows": 50,
        "default_action": "keep",  # Default for undefined columns
        "actions": {
            # Only define the important ones
            "customer_id": "drop",
            "account_id": "drop",
            "transaction_id": "drop", 
            "first_name": "anonymize:first_name",
            "last_name": "anonymize:last_name",
            "email_address": "anonymize:email",
            "phone_number": "anonymize:phone",
            "social_security_number": "anonymize:ssn",
            "annual_income": "synthesize:gaussian",
            "credit_score": "synthesize:gaussian",
        }
    }
    
    result = synthkit.generate(df, smart_template)
    print(f"Generated {len(result)} rows")
    print(f"Explicitly defined: {len(smart_template['actions'])} columns")
    print(f"Default action applied to: {len(df.columns) - len(smart_template['actions'])} columns")

def demonstrate_wildcard_patterns():
    """Show using wildcard patterns for bulk actions"""
    print("\n=== 3. Using Wildcard Patterns ===")
    
    df = create_large_dataset()
    synthkit = SynthKit(seed=42)
    
    # Use wildcards to match multiple columns at once
    pattern_template = {
        "target_rows": 50,
        "default_action": "keep",
        "actions": {
            # Wildcard patterns - much more efficient!
            "*_id": "drop",           # Drops: customer_id, account_id, transaction_id
            "*id": "drop",            # Catches any other ID columns
            "*name*": "anonymize:name", # Handles: first_name, last_name, full_name
            "*email*": "anonymize:email", # Handles: email_address
            "*phone*": "anonymize:phone", # Handles: phone_number  
            "*address*": "anonymize:address", # Handles: home_address, billing_address
            "*social*": "anonymize:ssn",      # Handles: social_security_number
            "*income*": "synthesize:gaussian", # Handles: annual_income
            "*score*": "synthesize:gaussian",  # Handles: credit_score
            "*balance*": "synthesize:gaussian", # Handles: account_balance
            "user_*": "drop",         # Drops all user preference/setting columns
        }
    }
    
    result = synthkit.generate(df, pattern_template)
    print(f"Generated {len(result)} rows using patterns")
    print("Columns in result:", result.columns.tolist())
    
    # Show which patterns matched what
    print("\nPattern matching results:")
    from synthkit.pattern_matcher import PatternMatcher
    for pattern, action in pattern_template['actions'].items():
        if PatternMatcher._is_pattern(pattern):
            matches = PatternMatcher._match_pattern(pattern, df.columns.tolist())
            if matches:
                print(f"  '{pattern}' → {action}: {matches}")

def demonstrate_unique_ids():
    """Show unique ID generation for ID columns"""
    print("\n=== 4. Unique ID Generation ===")
    
    df = create_large_dataset()
    synthkit = SynthKit(seed=42)
    
    # Use unique_id for ID columns instead of dropping them
    id_template = {
        "target_rows": 20,  # Small for demo
        "default_action": "keep",
        "actions": {
            "*_id": "anonymize:unique_id",  # Generate sequential IDs
            "*name*": "anonymize:name",
            "annual_income": "synthesize:gaussian",
        }
    }
    
    result = synthkit.generate(df, id_template)
    print(f"Generated {len(result)} rows with unique IDs")
    print("Sample showing ID columns:")
    id_cols = [col for col in result.columns if 'id' in col.lower()]
    if id_cols:
        print(result[id_cols + ['first_name', 'annual_income']].head())

def demonstrate_mixed_approaches():
    """Show combining multiple approaches"""
    print("\n=== 5. Mixed Approach: Template Creation + Manual Override ===")
    
    df = create_large_dataset()
    synthkit = SynthKit(seed=42)
    
    # Start with basic template creation
    template = synthkit.create_template(
        df, 
        target_rows=50,
        default_action="synthesize:gaussian",  # More aggressive default
    )
    
    # Add specific actions manually
    template.actions.update({
        "*_id": "anonymize:unique_id",    # Generate unique IDs
        "*name*": "anonymize:name",       # Anonymize names
        "*email*": "anonymize:email",     # Anonymize emails
        "state": "keep",                  # Keep states as-is
        "city": "keep",                   # Keep cities as-is
        "job_category": "keep",           # Keep job categories
        "account_balance": "synthesize:ctgan",  # Use better synthesis method
    })
    
    print("Final template (basic + manual overrides):")
    for col, action in sorted(template.actions.items()):
        print(f"  {col}: {action}")
    
    result = synthkit.generate(df, template)
    print(f"\nGenerated {len(result)} rows with mixed approach")
    print("Sample of results:")
    sample_cols = ['customer_id', 'first_name', 'state', 'city', 'account_balance']
    available_cols = [col for col in sample_cols if col in result.columns]
    if available_cols:
        print(result[available_cols].head())

def main():
    """Run all demonstrations"""
    print("SynthKit Large Dataset Examples")
    print("=" * 50)
    
    demonstrate_basic_approach()
    demonstrate_default_action()
    demonstrate_wildcard_patterns()
    demonstrate_unique_ids()
    demonstrate_mixed_approaches()
    
    print("\n" + "=" * 50)
    print("Key Takeaways:")
    print("1. Use 'default_action' to handle many columns without explicit definition")
    print("2. Use wildcard patterns (*_id, *name*, etc.) for bulk actions")
    print("3. Use 'anonymize:unique_id' for ID columns to generate sequential numbers")
    print("4. Combine approaches: default_action + patterns + manual overrides")
    print("5. You don't need to define every single column manually!")

if __name__ == "__main__":
    main()