"""
Tests for MessageValidator.
"""

import pytest
from pine_memory.validator import MessageValidator

# A list of valid message formats to be used in tests
VALID_MESSAGES_LIST = [
    ("Hello, world!", [{"role": "user", "content": "Hello, world!"}]),
    (
        [{"role": "user", "content": "First message."}],
        [{"role": "user", "content": "First message."}],
    ),
    (
        [
            {"role": "user", "content": "User message."},
            {"role": "assistant", "content": "Assistant response."},
        ],
        [
            {"role": "user", "content": "User message."},
            {"role": "assistant", "content": "Assistant response."},
        ],
    ),
]

# A list of invalid message formats and their expected error messages
INVALID_MESSAGES_LIST = [
    (None, "Messages must be either a string or a list of dictionaries"),
    (123, "Messages must be either a string or a list of dictionaries"),
    ({}, "Messages must be either a string or a list of dictionaries"),
    ([1, 2, 3], "Message at index 0 must be a dictionary"),
    ([{"wrong_key": "user", "content": "Hi"}], "Message at index 0 must have a 'role' field"),
    ([{"role": "user", "wrong_key": "Hi"}], "Message at index 0 must have a 'content' field"),
    (
        [{"role": "system", "content": "System message"}],
        "Message at index 0 has invalid role 'system'. Must be 'user' or 'assistant'",
    ),
    ([{"role": "user", "content": 12345}], "Message at index 0 content must be a string"),
    (
        [
            {"role": "user", "content": "This is valid."},
            {"role": "user"}, # Invalid message
        ],
        "Message at index 1 must have a 'content' field"
    ),
]


class TestMessageValidator:
    """Test suite for the MessageValidator class."""

    @pytest.mark.parametrize("input_messages, expected_output", VALID_MESSAGES_LIST)
    def test_validate_messages_with_valid_formats(self, input_messages, expected_output):
        """
        Should correctly normalize valid message formats.
        """
        assert MessageValidator.validate_messages(input_messages) == expected_output

    @pytest.mark.parametrize("invalid_input, error_message", INVALID_MESSAGES_LIST)
    def test_validate_messages_with_invalid_formats_raises_value_error(self, invalid_input, error_message):
        """
        Should raise ValueError for invalid message formats.
        """
        with pytest.raises(ValueError, match=error_message):
            MessageValidator.validate_messages(invalid_input)

    @pytest.mark.parametrize("input_messages, _", VALID_MESSAGES_LIST)
    def test_is_valid_message_format_with_valid_formats_returns_true(self, input_messages, _):
        """
        Should return True for all valid message formats without raising exceptions.
        """
        assert MessageValidator.is_valid_message_format(input_messages) is True

    @pytest.mark.parametrize("invalid_input, _", INVALID_MESSAGES_LIST)
    def test_is_valid_message_format_with_invalid_formats_returns_false(self, invalid_input, _):
        """
        Should return False for all invalid message formats and not raise exceptions.
        """
        assert MessageValidator.is_valid_message_format(invalid_input) is False

    def test_validate_messages_with_empty_list(self):
        """
        Should accept an empty list and return it as is.
        This is a valid case as it might represent no new messages to add.
        """
        assert MessageValidator.validate_messages([]) == []

    def test_is_valid_message_format_with_empty_list(self):
        """
        Should return True for an empty list.
        """
        assert MessageValidator.is_valid_message_format([]) is True
