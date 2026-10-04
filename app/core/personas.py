"""
Backward-compatibility proxy for app.domains.interview.personas.
"""
from app.domains.interview.personas import (
    PersonaType,
    PERSONA_PROMPTS,
    get_persona_prompt
)

__all__ = ["PersonaType", "PERSONA_PROMPTS", "get_persona_prompt"]
