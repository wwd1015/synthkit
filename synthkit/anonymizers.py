"""
Anonymization functionality using Faker and Presidio
"""

from faker import Faker
from typing import Any, Dict, Optional
import pandas as pd


class Anonymizer:
    """Handles anonymization of sensitive data"""
    
    def __init__(self, locale: str = 'en_US', seed: Optional[int] = None):
        """Initialize anonymizer with Faker instance"""
        self.fake = Faker(locale)
        if seed is not None:
            Faker.seed(seed)
        self._row_counter = 0  # For generating sequential IDs
    
    def anonymize_value(self, value: Any, anonymization_type: str) -> Any:
        """Anonymize a single value based on type"""
        if pd.isna(value):
            return value
        
        # Handle special ID anonymization first
        if anonymization_type == 'unique_id':
            self._row_counter += 1
            return self._row_counter
        
        anonymization_map = {
            'name': self.fake.name,
            'first_name': self.fake.first_name,
            'last_name': self.fake.last_name,
            'email': self.fake.email,
            'phone': self.fake.phone_number,
            'address': self.fake.address,
            'city': self.fake.city,
            'state': self.fake.state,
            'zipcode': self.fake.zipcode,
            'country': self.fake.country,
            'ssn': self.fake.ssn,
            'credit_card': self.fake.credit_card_number,
            'company': self.fake.company,
            'job': self.fake.job,
            'url': self.fake.url,
            'ipv4': self.fake.ipv4,
            'date': self.fake.date,
            'datetime': self.fake.date_time,
            'text': self.fake.text,
            'sentence': self.fake.sentence,
            'word': self.fake.word,
            'unique_id': lambda: None,  # Handled above, this is just for get_supported_types
        }
        
        if anonymization_type in anonymization_map:
            return anonymization_map[anonymization_type]()
        else:
            raise ValueError(f"Unsupported anonymization type: {anonymization_type}")
    
    def anonymize_column(self, series: pd.Series, anonymization_type: str) -> pd.Series:
        """Anonymize an entire pandas Series"""
        # Reset counter for unique_id to ensure sequential numbering per column
        if anonymization_type == 'unique_id':
            self._row_counter = 0
        
        return series.apply(lambda x: self.anonymize_value(x, anonymization_type))
    
    def get_supported_types(self) -> list:
        """Return list of supported anonymization types"""
        return [
            'name', 'first_name', 'last_name', 'email', 'phone', 'address',
            'city', 'state', 'zipcode', 'country', 'ssn', 'credit_card',
            'company', 'job', 'url', 'ipv4', 'date', 'datetime', 
            'text', 'sentence', 'word', 'unique_id'
        ]