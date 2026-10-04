from dataclasses import dataclass
from typing import Optional
from app.domains.interview.personas import get_persona_prompt, PersonaType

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
    """
    if persona is None:
        persona_val = PersonaType.STRICT_TECH_LEAD.value
    else:
        persona_val = persona.value if hasattr(persona, "value") else str(persona)

    persona_prompt = get_persona_prompt(persona_val)

    if not target_role:
        target_role = "Software Engineer"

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
