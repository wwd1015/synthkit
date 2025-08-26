"""
Template parsing and validation for SynthKit
"""

import json
import yaml
from typing import Dict, Any, Union
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Template:
    """Represents a SynthKit template configuration"""
    target_rows: int
    actions: Dict[str, str]
    default_action: str = "keep"  # Default action for columns not specified
    
    def validate(self) -> None:
        """Validate template configuration"""
        if self.target_rows <= 0:
            raise ValueError("target_rows must be positive")
        
        valid_actions = ["drop", "keep"]
        valid_prefixes = ["anonymize:", "synthesize:"]
        
        # Validate default action
        if (self.default_action not in valid_actions and 
            not any(self.default_action.startswith(p) for p in valid_prefixes)):
            raise ValueError(f"Invalid default_action '{self.default_action}'")
        
        # Validate specific actions
        for field, action in self.actions.items():
            if action not in valid_actions and not any(action.startswith(p) for p in valid_prefixes):
                raise ValueError(f"Invalid action '{action}' for field '{field}'")


class TemplateParser:
    """Parser for SynthKit template files"""
    
    @staticmethod
    def from_file(file_path: Union[str, Path]) -> Template:
        """Load template from YAML or JSON file"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Template file not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            if file_path.suffix.lower() in ['.yaml', '.yml']:
                data = yaml.safe_load(f)
            elif file_path.suffix.lower() == '.json':
                data = json.load(f)
            else:
                raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        return TemplateParser.from_dict(data)
    
    @staticmethod
    def from_dict(data: Dict[str, Any]) -> Template:
        """Create template from dictionary"""
        if 'target_rows' not in data:
            raise ValueError("Template must include 'target_rows'")
        
        if 'actions' not in data:
            raise ValueError("Template must include 'actions'")
        
        template = Template(
            target_rows=data['target_rows'],
            actions=data['actions'],
            default_action=data.get('default_action', 'keep')
        )
        
        template.validate()
        return template
    
    @staticmethod
    def to_file(template: Template, file_path: Union[str, Path]) -> None:
        """Save template to YAML file"""
        file_path = Path(file_path)
        
        data = {
            'target_rows': template.target_rows,
            'actions': template.actions
        }
        
        # Only include default_action if it's not the default value
        if template.default_action != 'keep':
            data['default_action'] = template.default_action
        
        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)