"""
Wrappers module for chatbot API interfaces.
Contains chatbot wrapper implementations for different services.
"""

# Import available wrappers
try:
    from .chatgpt_wrapper import app as chatgpt_app
    __all__ = ['chatgpt_app']
except ImportError:
    __all__ = []
