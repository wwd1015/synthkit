"""
Pattern matching utilities for SynthKit templates
"""

import re
from typing import Dict, List


class PatternMatcher:
    """Handles pattern matching for bulk column actions"""
    
    @staticmethod
    def expand_patterns(columns: List[str], actions: Dict[str, str]) -> Dict[str, str]:
        """
        Expand wildcard patterns in actions to specific column actions
        
        Args:
            columns: List of column names in the dataset
            actions: Dictionary with patterns and specific column names
            
        Returns:
            Expanded actions dictionary with specific column mappings
        """
        expanded_actions = {}
        
        # First, handle specific column names (no patterns)
        for col_pattern, action in actions.items():
            if not PatternMatcher._is_pattern(col_pattern):
                if col_pattern in columns:
                    expanded_actions[col_pattern] = action
        
        # Then, handle patterns
        for col_pattern, action in actions.items():
            if PatternMatcher._is_pattern(col_pattern):
                matching_columns = PatternMatcher._match_pattern(col_pattern, columns)
                for col in matching_columns:
                    # Don't override specific column actions with pattern matches
                    if col not in expanded_actions:
                        expanded_actions[col] = action
        
        return expanded_actions
    
    @staticmethod
    def _is_pattern(col_name: str) -> bool:
        """Check if a column name contains wildcard patterns"""
        return '*' in col_name or '?' in col_name or '[' in col_name
    
    @staticmethod
    def _match_pattern(pattern: str, columns: List[str]) -> List[str]:
        """
        Match a wildcard pattern against column names
        
        Supports:
        - * : matches any sequence of characters
        - ? : matches any single character
        - [abc] : matches any character in brackets
        - [a-z] : matches any character in range
        """
        # Convert shell-style wildcards to regex
        regex_pattern = pattern.replace('*', '.*').replace('?', '.')
        
        # Handle character classes [abc] and ranges [a-z]
        regex_pattern = re.sub(r'\[([^\]]+)\]', r'[\1]', regex_pattern)
        
        # Anchor the pattern to match the entire string
        regex_pattern = f'^{regex_pattern}$'
        
        try:
            compiled_pattern = re.compile(regex_pattern, re.IGNORECASE)
            return [col for col in columns if compiled_pattern.match(col)]
        except re.error:
            # If regex compilation fails, treat as literal string
            return [col for col in columns if col == pattern]
    
    @staticmethod
    def get_predefined_patterns() -> Dict[str, str]:
        """
        Get common predefined patterns for different data types
        
        Returns:
            Dictionary of pattern names and their descriptions
        """
        return {
            'id_columns': '*id*,*_id,id_*',
            'name_columns': '*name*,*_name,name_*',
            'email_columns': '*email*,*_email,email_*',
            'phone_columns': '*phone*,*_phone,phone_*',
            'address_columns': '*address*,*_address,address_*,*street*,*city*,*zip*',
            'date_columns': '*date*,*_date,date_*,*time*,*_time,time_*',
            'numeric_columns': '*amount*,*_amount,*price*,*_price,*salary*,*income*',
        }
    
    @staticmethod
    def apply_bulk_action(columns: List[str], pattern_type: str, action: str) -> Dict[str, str]:
        """
        Apply a bulk action to columns matching a predefined pattern type
        
        Args:
            columns: List of column names
            pattern_type: Type of pattern (e.g., 'id_columns', 'name_columns')
            action: Action to apply to matching columns
            
        Returns:
            Dictionary mapping matching columns to the action
        """
        patterns = PatternMatcher.get_predefined_patterns()
        
        if pattern_type not in patterns:
            raise ValueError(f"Unknown pattern type: {pattern_type}")
        
        pattern_list = patterns[pattern_type].split(',')
        actions = {}
        
        for pattern in pattern_list:
            pattern = pattern.strip()
            matching_columns = PatternMatcher._match_pattern(pattern, columns)
            for col in matching_columns:
                if col not in actions:  # Don't override existing actions
                    actions[col] = action
        
        return actions