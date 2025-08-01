"""
Message validator for Pine Memory.

Handles validation and normalization of user and assistant messages.
"""

from typing import List, Dict, Union


class MessageValidator:
    """Validator for user and assistant messages."""

    @staticmethod
    def validate_messages(messages: Union[str, List[Dict[str, str]]]) -> List[Dict[str, str]]:
        """
        Validate and normalize messages format.
        
        Args:
            messages: Either a string or list of message dictionaries
            
        Returns:
            List of validated message dictionaries
            
        Raises:
            ValueError: If messages format is invalid
        """
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]

        if not isinstance(messages, list):
            raise ValueError("Messages must be either a string or a list of dictionaries")

        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise ValueError(f"Message at index {i} must be a dictionary")

            if "role" not in message:
                raise ValueError(f"Message at index {i} must have a 'role' field")

            if "content" not in message:
                raise ValueError(f"Message at index {i} must have a 'content' field")

            if message["role"] not in ["user", "assistant"]:
                raise ValueError(
                    f"Message at index {i} has invalid role '{message['role']}'. "
                    "Must be 'user' or 'assistant'"
                )

            if not isinstance(message["content"], str):
                raise ValueError(f"Message at index {i} content must be a string")

        return messages

    @staticmethod
    def is_valid_message_format(messages: Union[str, List[Dict[str, str]]]) -> bool:
        """
        Check if messages format is valid without raising exceptions.
        
        Args:
            messages: Either a string or list of message dictionaries
            
        Returns:
            True if valid, False otherwise
        """
        try:
            MessageValidator.validate_messages(messages)
            return True
        except ValueError:
            return False
