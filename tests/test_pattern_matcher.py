"""
Tests for pattern matcher module - regex escaping edge cases
"""

import pytest
from synthkit.pattern_matcher import PatternMatcher


class TestPatternMatcherEscaping:
    """Test regex escaping in pattern matcher"""

    def test_pattern_with_dots(self):
        """Test that dots in column names are treated as literal"""
        columns = ['user.name', 'user.email', 'username', 'useremail']
        result = PatternMatcher._match_pattern('user.*', columns)
        # Should match all (wildcard *), but dot should be literal in non-wildcard context
        assert 'user.name' in result
        assert 'user.email' in result

    def test_pattern_with_parens(self):
        """Test that parentheses in patterns are escaped"""
        columns = ['count(id)', 'sum(amount)', 'count_id']
        result = PatternMatcher._match_pattern('count(id)', columns)
        assert result == ['count(id)']

    def test_pattern_with_plus(self):
        """Test that plus signs are escaped"""
        columns = ['col+1', 'col1', 'col11']
        result = PatternMatcher._match_pattern('col+1', columns)
        assert result == ['col+1']

    def test_wildcard_with_special_chars(self):
        """Test wildcard matching when column names have special regex chars"""
        columns = ['price($)', 'price(€)', 'price_usd', 'total.price']
        result = PatternMatcher._match_pattern('price*', columns)
        assert 'price($)' in result
        assert 'price(€)' in result
        assert 'price_usd' in result

    def test_question_mark_wildcard(self):
        """Test ? wildcard matches exactly one character"""
        columns = ['col1', 'col2', 'col10', 'col']
        result = PatternMatcher._match_pattern('col?', columns)
        assert 'col1' in result
        assert 'col2' in result
        assert 'col10' not in result
        assert 'col' not in result

    def test_bracket_pattern(self):
        """Test [abc] character class matching"""
        columns = ['col_a', 'col_b', 'col_c', 'col_d']
        result = PatternMatcher._match_pattern('col_[abc]', columns)
        assert 'col_a' in result
        assert 'col_b' in result
        assert 'col_c' in result
        assert 'col_d' not in result

    def test_expand_patterns_with_special_chars(self):
        """Test expand_patterns handles special chars in column names"""
        columns = ['price($)', 'count(items)', 'total']
        actions = {'price*': 'drop', 'total': 'keep'}
        result = PatternMatcher.expand_patterns(columns, actions)
        assert result.get('price($)') == 'drop'
        assert result.get('total') == 'keep'

    def test_regex_error_fallback(self):
        """Test that invalid regex patterns fall back to literal matching"""
        # Create a pattern that will cause re.error after our transformations
        # A bare [ without closing ] after unescaping will fail
        columns = ['col[', 'col']
        # This pattern has unbalanced bracket after unescaping
        result = PatternMatcher._match_pattern('[', columns)
        # Falls back to literal match
        assert result == []


class TestPatternMatcherBulkAction:
    """Test cases for bulk action functionality"""

    def test_apply_bulk_action_id_columns(self):
        """Test applying bulk action to id columns"""
        columns = ['user_id', 'order_id', 'name', 'email_address']
        result = PatternMatcher.apply_bulk_action(columns, 'id_columns', 'drop')
        assert 'user_id' in result
        assert 'order_id' in result
        assert 'name' not in result

    def test_apply_bulk_action_name_columns(self):
        """Test applying bulk action to name columns"""
        columns = ['first_name', 'last_name', 'name_full', 'age']
        result = PatternMatcher.apply_bulk_action(columns, 'name_columns', 'anonymize:name')
        assert 'first_name' in result
        assert 'last_name' in result
        assert 'name_full' in result
        assert 'age' not in result

    def test_apply_bulk_action_unknown_pattern_type(self):
        """Test that unknown pattern type raises error"""
        with pytest.raises(ValueError, match="Unknown pattern type"):
            PatternMatcher.apply_bulk_action(['col1'], 'unknown_type', 'drop')

    def test_get_predefined_patterns(self):
        """Test getting predefined patterns"""
        patterns = PatternMatcher.get_predefined_patterns()
        assert isinstance(patterns, dict)
        assert 'id_columns' in patterns
        assert 'name_columns' in patterns
        assert 'email_columns' in patterns
        assert 'date_columns' in patterns
        assert 'numeric_columns' in patterns
