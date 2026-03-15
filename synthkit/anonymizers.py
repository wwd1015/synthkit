"""
Anonymization functionality using Faker and Presidio
"""

from faker import Faker
from typing import Any, Callable, Dict, List, Optional
import pandas as pd


class Anonymizer:
    """Handles anonymization of sensitive data"""

    _custom_types: Dict[str, Callable] = {}

    def __init__(self, locale: str = 'en_US', seed: Optional[int] = None):
        """Initialize anonymizer with Faker instance"""
        self.fake = Faker(locale)
        if seed is not None:
            Faker.seed(seed)
            self.fake.seed_instance(seed)
        self._row_counter = 0  # For generating sequential IDs

        # Build anonymization map once in __init__
        # Map type names to Faker method names for deferred lookup
        _type_to_method = {
            'name': 'name',
            'first_name': 'first_name',
            'last_name': 'last_name',
            'email': 'email',
            'phone': 'phone_number',
            'address': 'address',
            'city': 'city',
            'state': 'state',
            'zipcode': 'zipcode',
            'country': 'country',
            'ssn': 'ssn',
            'credit_card': 'credit_card_number',
            'company': 'company',
            'job': 'job',
            'url': 'url',
            'ipv4': 'ipv4',
            'date': 'date',
            'datetime': 'date_time',
            'text': 'text',
            'sentence': 'sentence',
            'word': 'word',
        }
        self._anonymization_map: Dict[str, Callable] = {}
        for type_name, method_name in _type_to_method.items():
            if hasattr(self.fake, method_name):
                self._anonymization_map[type_name] = getattr(self.fake, method_name)
        self._anonymization_map['unique_id'] = lambda: None  # Handled specially

        # Merge in any registered custom types
        for name, func in self._custom_types.items():
            if name not in self._anonymization_map:
                self._anonymization_map[name] = func

    @classmethod
    def register(cls, name: str, func: Callable) -> None:
        """Register a custom anonymization type"""
        cls._custom_types[name] = func

    @classmethod
    def register_type(cls, name: str):
        """Decorator to register a custom anonymization type"""
        def decorator(func: Callable) -> Callable:
            cls._custom_types[name] = func
            return func
        return decorator

    def anonymize_value(self, value: Any, anonymization_type: str) -> Any:
        """Anonymize a single value based on type"""
        if pd.isna(value):
            return value

        # Handle special ID anonymization first
        if anonymization_type == 'unique_id':
            self._row_counter += 1
            return self._row_counter

        if anonymization_type in self._anonymization_map:
            return self._anonymization_map[anonymization_type]()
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
        return list(self._anonymization_map.keys())
