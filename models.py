from typing import List, Dict, Union, Any, Literal, Optional
from pydantic import BaseModel

from modules.client import Event


class Content(BaseModel):
    type: Literal["text"]
    text: Optional[str] = None


class Message(BaseModel):
    type: Literal["human", "ai"]
    content: Union[str, List[Content], Dict[str, Any]]


class Chat(BaseModel):
    message: Message
    events: List[Event] = []
    metadata: Dict[str, Any] = {}
