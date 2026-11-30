from .user_simulator import OllamaUserSimulator

# Create aliases for backward compatibility
UniversalUserSimulator = OllamaUserSimulator
UserSimulator = OllamaUserSimulator

__all__ = [
    'OllamaUserSimulator',
    'UniversalUserSimulator', 
    'UserSimulator'
]
