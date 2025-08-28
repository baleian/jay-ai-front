import json
from typing import Iterator, AsyncIterator, Dict, Any, List

from pydantic import BaseModel
import httpx

import config


BASE_URL = config.AGENT_SERVICE_URL


class Event(BaseModel):
    message: Dict[str, Any]
    metadata: Dict[str, Any]


class StreamingState(BaseModel):
    is_node_started: bool = False
    reasoning_content: str = ""
    content: str = ""
    events: List[Event] = []
    

class StreamingEventHandler:

    state: StreamingState = None

    def __init__(self):
        self.state = StreamingState()

    def on_start(self):
        pass

    def on_event(self, event: Event):
        pass

    def on_success(self):
        pass

    def on_error(self, e: Exception):
        pass

    def on_finish(self):
        pass

    def on_model_start(self, event: Event):
        self.state.is_node_started = True
        self.state.reasoning_content = ""
        self.state.content = ""
        
    def on_model_end(self, event: Event):
        copied_event = event.model_copy(deep=True)
        # Update to full streamed content
        if self.state.content:
            copied_event.message["content"] = self.state.content
        # Update to full streamed reasoning content
        if self.state.reasoning_content:
            copied_event.message["additional_kwargs"]["reasoning_content"] = self.state.reasoning_content
        # Tool calls are already included the copied event
        self.state.events.append(copied_event)
        self.state.is_node_started = False

    def on_content_start(self, event: Event):
        pass

    def on_content_stream(self, event: Event):
        self.state.content += event.message["content"]

    def on_content_end(self, event: Event):
        pass

    def on_reasoning_content_start(self, event: Event):
        pass

    def on_reasoning_content_stream(self, event: Event):
        self.state.reasoning_content += event.message["additional_kwargs"]["reasoning_content"]

    def on_reasoning_content_end(self, event: Event):
        pass

    def on_tool_call(self, event: Event, tool_call: Dict[str, Any]):
        pass

    def on_tool_call_result(self, event: Event):
        self.state.content = event.message["content"]
        self.state.events.append(event.model_copy(deep=True))

    def _dispatch_event(self, event: Event):
        if event.message["type"] == "AIMessageChunk":
            # Handle model start
            if not self.state.is_node_started:
                self.on_model_start(event)
            
            # Handle reasoning content
            if "reasoning_content" in event.message["additional_kwargs"]:
                if not self.state.reasoning_content:
                    self.on_reasoning_content_start(event)
                self.on_reasoning_content_stream(event)
            else:
                if self.state.reasoning_content:
                    self.on_reasoning_content_end(event)
            
            # Handle message content
            if event.message["content"]:
                if not self.state.content:
                    self.on_content_start(event)
                self.on_content_stream(event)
            else:
                if self.state.content:
                    self.on_content_end(event)
            
            # Handle tool calls
            for tool_call in event.message.get("tool_calls", []):
                self.on_tool_call(event, tool_call)
            
            # Handle model end
            if self.state.is_node_started and event.message.get("response_metadata"):
                self.on_model_end(event)

        # Handle tool results
        elif event.message["type"] == "tool":
            self.on_tool_call_result(event)

    def run(self, stream: Iterator[Event]):
        try:
            self.on_start()
            for event in stream:
                self.on_event(event)
                self._dispatch_event(event)
            self.on_success()
        except Exception as e:
            self.on_error(e)
        finally:
            self.on_finish()

    async def async_run(self, stream: AsyncIterator[Event]):
        try:
            self.on_start()
            async for event in stream:
                self.on_event(event)
                self._dispatch_event(event)
            self.on_success()
        except Exception as e:
            self.on_error(e)
        finally:
            self.on_finish()


def _parse_chunk(chunk: str) -> Event:
    if not chunk.startswith("data: "):
        return None
    message_tuple = json.loads(chunk[6:])
    if not isinstance(message_tuple, list) or len(message_tuple) != 2:
        return None
    message, metadata = message_tuple[0], message_tuple[1]
    return Event(message=message, metadata=metadata)


def run_stream_messages(assistant_id: str, messages: List[Dict] = None) -> Iterator[Event]:
    url = f"{BASE_URL}/runs/stream"
    payload = dict(
        assistant_id=assistant_id, 
        input={"messages": messages}, 
        stream_mode=["messages-tuple"], 
        stream_subgraphs=True
    )
    with httpx.Client() as client:
        with client.stream("POST", url, json=payload, timeout=60) as response:
            for chunk in response.iter_lines():
                if chunk := _parse_chunk(chunk):
                    yield chunk


async def async_run_stream_messages(assistant_id: str, messages: List[Dict] = None) -> AsyncIterator[Event]:
    url = f"{BASE_URL}/runs/stream"
    payload = dict(
        assistant_id=assistant_id, 
        input={"messages": messages}, 
        stream_mode=["messages-tuple"], 
        stream_subgraphs=True
    )
    async with httpx.AsyncClient() as client:
        async with client.stream("POST", url, json=payload, timeout=60) as response:
            async for chunk in response.iter_lines():
                if chunk := _parse_chunk(chunk):
                    yield chunk


def list_assistants() -> Dict[str, Any]:
    url = f"{BASE_URL}/assistants/search"
    response = httpx.post(url, json={})
    response.raise_for_status()
    return response.json()


def search_assistants(graph_id: str) -> Dict[str, Any]:
    url = f"{BASE_URL}/assistants/search"
    payload = dict(graph_id=graph_id)
    response = httpx.post(url, json=payload)
    response.raise_for_status()
    return response.json()
