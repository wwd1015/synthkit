"""
Template parsing and validation for SynthKit
"""

import json
import logging
import yaml
from typing import Dict, Any, Union
from pathlib import Path
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Template:
    """Represents a SynthKit template configuration"""
    target_rows: int
    actions: Dict[str, str]
    default_action: str = "keep"  # Default action for columns not specified
    synthesis_method: str = "gaussian"  # Default synthesis method

    def validate(self) -> None:
        """Validate template configuration"""
        # Import here to avoid circular import at module level
        from .processors import SYNTHESIS_METHODS

        if self.target_rows <= 0:
            raise ValueError("target_rows must be positive")

        valid_actions = ["drop", "keep", "synthesize"]
        valid_prefixes = ["anonymize:", "synthesize:"]

        # Validate default action
        if (self.default_action not in valid_actions and
            not any(self.default_action.startswith(p) for p in valid_prefixes)):
            raise ValueError(f"Invalid default_action '{self.default_action}'")

        # Validate specific actions and normalize synthesize:<method>
        methods_found = set()
        for field_name, action in list(self.actions.items()):
            if action not in valid_actions and not any(action.startswith(p) for p in valid_prefixes):
                raise ValueError(f"Invalid action '{action}' for field '{field_name}'")
            # Extract synthesis methods from actions
            if action.startswith("synthesize:"):
                methods_found.add(action.split(":", 1)[1].lower())

        # If synthesize:<method> actions found, normalize to bare "synthesize"
        # and extract method to template level
        if methods_found:
            if len(methods_found) > 1:
                raise ValueError(
                    f"Mixed synthesis methods found in actions: {methods_found}. "
                    "Use a single method across all synthesize actions, or set "
                    "synthesis_method at the template level and use bare 'synthesize'."
                )
            extracted_method = methods_found.pop()
            self.synthesis_method = extracted_method
            # Normalize synthesize:<method> to bare "synthesize"
            for field_name, action in list(self.actions.items()):
                if action.startswith("synthesize:"):
                    self.actions[field_name] = "synthesize"

        # Validate synthesis_method against canonical list
        if self.synthesis_method.lower() not in SYNTHESIS_METHODS:
            raise ValueError(
                f"Invalid synthesis_method '{self.synthesis_method}'. "
                f"Valid methods: {list(SYNTHESIS_METHODS.keys())}"
            )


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
            default_action=data.get('default_action', 'keep'),
            synthesis_method=data.get('synthesis_method', 'gaussian'),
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

        # Only include synthesis_method if it's not the default value
        if template.synthesis_method != 'gaussian':
            data['synthesis_method'] = template.synthesis_method

        with open(file_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)
