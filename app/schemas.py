from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any


class ParseRequest(BaseModel):
    text: str
    context: Dict[str, Any] = Field(default_factory=dict)


class ParseResponse(BaseModel):
    intent: str
    confidence: float
    entities: Dict[str, Any] = Field(default_factory=dict)
    missing: List[str] = Field(default_factory=list)
    suggested_next_step: str
    reply_hint: Optional[str] = None
