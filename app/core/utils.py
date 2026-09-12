"""
Utility functions for shared logic across the application.
"""
from dataclasses import dataclass
from typing import Optional
from app.core.personas import get_persona_prompt, PersonaType


@dataclass
class RequestContext:
    """Container for resolved request context."""
    persona_val: str
    persona_prompt: str
    target_role: str
    seniority: str


def resolve_request_context(
    persona: Optional[object] = None,
    target_role: Optional[str] = None,
    seniority_level: Optional[object] = None
) -> RequestContext:
    """
    Resolve request context with proper defaults and enum handling.

    Args:
        persona: Persona enum or string
        target_role: Target role string
        seniority_level: Seniority level enum or string

    Returns:
        RequestContext: Resolved context with defaults applied
    """
    # Resolve persona
    if persona is None:
        persona_val = PersonaType.STRICT_TECH_LEAD.value
    else:
        persona_val = persona.value if hasattr(persona, "value") else str(persona)

    persona_prompt = get_persona_prompt(persona_val)

    # Resolve target_role
    if not target_role:
        target_role = "Software Engineer"

    # Resolve seniority
    if seniority_level is None:
        seniority = "junior"
    else:
        seniority = seniority_level.value if hasattr(seniority_level, "value") else str(seniority_level)
        if not seniority:
            seniority = "junior"

    return RequestContext(
        persona_val=persona_val,
        persona_prompt=persona_prompt,
        target_role=target_role,
        seniority=seniority
    )