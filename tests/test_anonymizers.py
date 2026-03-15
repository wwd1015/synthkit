"""
Tests for anonymizers module
"""

import pytest
import pandas as pd
import numpy as np
from synthkit.anonymizers import Anonymizer


class TestAnonymizer:
    """Test cases for Anonymizer class"""

    @pytest.fixture
    def anonymizer(self):
        """Create anonymizer instance for testing"""
        return Anonymizer(seed=42)

    def test_init_with_seed(self):
        """Test Anonymizer initialization with seed"""
        anonymizer = Anonymizer(seed=42)
        # Verify that seed affects randomness
        value1 = anonymizer.anonymize_value("John", "name")

        anonymizer2 = Anonymizer(seed=42)
        value2 = anonymizer2.anonymize_value("John", "name")

        assert value1 == value2  # Should be same with same seed

    def test_init_with_locale(self):
        """Test Anonymizer initialization with different locale"""
        anonymizer = Anonymizer(locale='en_GB', seed=42)
        # Should work without error
        value = anonymizer.anonymize_value("John", "name")
        assert isinstance(value, str)
        assert len(value) > 0

    def test_anonymize_name(self, anonymizer):
        """Test name anonymization"""
        result = anonymizer.anonymize_value("John Doe", "name")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "John Doe"  # Should be different

    def test_anonymize_email(self, anonymizer):
        """Test email anonymization"""
        result = anonymizer.anonymize_value("john@example.com", "email")
        assert isinstance(result, str)
        assert "@" in result  # Should be valid email format
        assert result != "john@example.com"

    def test_anonymize_phone(self, anonymizer):
        """Test phone anonymization"""
        result = anonymizer.anonymize_value("555-123-4567", "phone")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "555-123-4567"

    def test_anonymize_address(self, anonymizer):
        """Test address anonymization"""
        result = anonymizer.anonymize_value("123 Main St", "address")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "123 Main St"

    def test_anonymize_ssn(self, anonymizer):
        """Test SSN anonymization"""
        result = anonymizer.anonymize_value("123-45-6789", "ssn")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "123-45-6789"

    def test_anonymize_credit_card(self, anonymizer):
        """Test credit card anonymization"""
        result = anonymizer.anonymize_value("4111111111111111", "credit_card")
        assert isinstance(result, str)
        assert result.isdigit()  # Should be all digits
        assert result != "4111111111111111"

    def test_anonymize_company(self, anonymizer):
        """Test company anonymization"""
        result = anonymizer.anonymize_value("Acme Corp", "company")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "Acme Corp"

    def test_anonymize_url(self, anonymizer):
        """Test URL anonymization"""
        result = anonymizer.anonymize_value("https://example.com", "url")
        assert isinstance(result, str)
        assert result.startswith("http")  # Should be valid URL
        assert result != "https://example.com"

    def test_anonymize_ipv4(self, anonymizer):
        """Test IPv4 anonymization"""
        result = anonymizer.anonymize_value("192.168.1.1", "ipv4")
        assert isinstance(result, str)
        assert len(result.split('.')) == 4  # Should have 4 parts
        assert result != "192.168.1.1"

    def test_anonymize_date(self, anonymizer):
        """Test date anonymization"""
        result = anonymizer.anonymize_value("2023-01-01", "date")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "2023-01-01"

    def test_anonymize_text(self, anonymizer):
        """Test text anonymization"""
        result = anonymizer.anonymize_value("Some sample text", "text")
        assert isinstance(result, str)
        assert len(result) > 0
        assert result != "Some sample text"

    def test_anonymize_nan_value(self, anonymizer):
        """Test that NaN values are preserved"""
        result = anonymizer.anonymize_value(np.nan, "name")
        assert pd.isna(result)

    def test_anonymize_none_value(self, anonymizer):
        """Test that None values are preserved"""
        result = anonymizer.anonymize_value(None, "name")
        assert result is None

    def test_unsupported_anonymization_type(self, anonymizer):
        """Test that unsupported type raises error"""
        with pytest.raises(ValueError, match="Unsupported anonymization type"):
            anonymizer.anonymize_value("test", "unsupported_type")

    def test_anonymize_column(self, anonymizer):
        """Test anonymizing entire pandas Series"""
        data = pd.Series(['John Doe', 'Jane Smith', 'Bob Johnson'])
        result = anonymizer.anonymize_column(data, 'name')

        assert isinstance(result, pd.Series)
        assert len(result) == len(data)
        assert all(isinstance(val, str) for val in result)
        assert all(original != new for original, new in zip(data, result))

    def test_anonymize_column_with_nan(self, anonymizer):
        """Test anonymizing Series with NaN values"""
        data = pd.Series(['John Doe', np.nan, 'Jane Smith', None])
        result = anonymizer.anonymize_column(data, 'name')

        assert isinstance(result, pd.Series)
        assert len(result) == len(data)
        assert pd.isna(result.iloc[1])  # NaN should remain NaN
        assert pd.isna(result.iloc[3])  # None should remain None
        assert isinstance(result.iloc[0], str)
        assert isinstance(result.iloc[2], str)

    def test_get_supported_types(self, anonymizer):
        """Test getting list of supported anonymization types"""
        types = anonymizer.get_supported_types()

        assert isinstance(types, list)
        assert len(types) > 0
        assert 'name' in types
        assert 'email' in types
        assert 'phone' in types
        assert 'address' in types
        assert 'ssn' in types
        assert 'company' in types

    def test_all_supported_types_work(self, anonymizer):
        """Test that all supported types can be used without error"""
        types = anonymizer.get_supported_types()

        for anon_type in types:
            try:
                result = anonymizer.anonymize_value("test_value", anon_type)
                assert result is not None
                # Most types return strings, but datetime returns datetime object
                # and unique_id returns int
            except Exception as e:
                pytest.fail(f"Anonymization type '{anon_type}' failed with error: {e}")

    def test_reproducibility_with_seed(self):
        """Test that same seed produces same results"""
        anonymizer1 = Anonymizer(seed=123)
        anonymizer2 = Anonymizer(seed=123)

        # Test multiple anonymization types
        test_types = ['name', 'email', 'phone', 'address']

        for anon_type in test_types:
            result1 = anonymizer1.anonymize_value("test", anon_type)
            result2 = anonymizer2.anonymize_value("test", anon_type)
            assert result1 == result2, f"Results differ for type {anon_type}"

    def test_different_seeds_produce_different_results(self):
        """Test that different seeds produce different results"""
        anonymizer1 = Anonymizer(seed=123)
        anonymizer2 = Anonymizer(seed=456)

        # Generate multiple values to increase chance of difference
        results1 = [anonymizer1.anonymize_value("test", "name") for _ in range(10)]
        results2 = [anonymizer2.anonymize_value("test", "name") for _ in range(10)]

        # At least some results should be different
        assert results1 != results2

    def test_edge_cases(self, anonymizer):
        """Test edge cases for anonymization"""
        # Empty string
        result = anonymizer.anonymize_value("", "name")
        assert isinstance(result, str)

        # Very long string
        long_string = "x" * 1000
        result = anonymizer.anonymize_value(long_string, "name")
        assert isinstance(result, str)

        # Numbers as strings
        result = anonymizer.anonymize_value("123", "name")
        assert isinstance(result, str)

    def test_column_anonymization_preserves_index(self, anonymizer):
        """Test that column anonymization preserves original index"""
        data = pd.Series(['John', 'Jane', 'Bob'], index=[10, 20, 30])
        result = anonymizer.anonymize_column(data, 'name')

        assert result.index.equals(data.index)
        assert len(result) == len(data)


class TestAnonymizerPluginRegistry:
    """Test cases for plugin registry"""

    def setup_method(self):
        """Clean up custom types before each test"""
        Anonymizer._custom_types.clear()

    def teardown_method(self):
        """Clean up custom types after each test"""
        Anonymizer._custom_types.clear()

    def test_register_custom_type(self):
        """Test registering a custom anonymization type"""
        Anonymizer.register('custom_id', lambda: 'CUSTOM-001')

        anonymizer = Anonymizer(seed=42)
        result = anonymizer.anonymize_value("test", "custom_id")
        assert result == 'CUSTOM-001'

    def test_register_type_decorator(self):
        """Test registering via decorator"""
        @Anonymizer.register_type('decorated_type')
        def generate_decorated():
            return 'DECORATED'

        anonymizer = Anonymizer(seed=42)
        result = anonymizer.anonymize_value("test", "decorated_type")
        assert result == 'DECORATED'

    def test_custom_type_in_supported_types(self):
        """Test that custom types appear in get_supported_types"""
        Anonymizer.register('my_custom', lambda: 'X')

        anonymizer = Anonymizer(seed=42)
        types = anonymizer.get_supported_types()
        assert 'my_custom' in types

    def test_custom_type_does_not_override_builtin(self):
        """Test that custom types don't override built-in types"""
        Anonymizer.register('name', lambda: 'SHOULD_NOT_OVERRIDE')

        anonymizer = Anonymizer(seed=42)
        result = anonymizer.anonymize_value("test", "name")
        # Built-in 'name' should take precedence
        assert result != 'SHOULD_NOT_OVERRIDE'

    def test_register_multiple_custom_types(self):
        """Test registering multiple custom types"""
        Anonymizer.register('type_a', lambda: 'A')
        Anonymizer.register('type_b', lambda: 'B')

        anonymizer = Anonymizer(seed=42)
        assert anonymizer.anonymize_value("x", "type_a") == 'A'
        assert anonymizer.anonymize_value("x", "type_b") == 'B'
