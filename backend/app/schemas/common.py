"""Shared Pydantic schema primitives."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict


class ORMModel(BaseModel):
    """Base schema configured for SQLAlchemy ORM serialization."""

    model_config = ConfigDict(from_attributes=True)


class MessageResponse(BaseModel):
    """Generic confirmation response."""

    message: str
    timestamp: datetime
