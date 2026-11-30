"""
Utilities module for helper functions and shared resources.
Contains logging, formatting, and common utility functions.
"""

# Import utility functions if they exist
__all__ = []

try:
    from .logger import format_conversation_for_display
    __all__.append('format_conversation_for_display')
except ImportError:
    pass

try:
    from .helpers import *
    __all__.extend(['helper_function1', 'helper_function2'])  # Add actual helper function names
except ImportError:
    pass

