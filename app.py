from typing import List, Dict, Union, Any, Iterator
import time

import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.elements.lib.mutable_status_container import StatusContainer

from modules.client import (
    list_assistants,
    run_stream_messages,
    StreamingEventHandler,
    Event,
)
from models import Chat, Message, Content


def initialize():
    if "initialized" in st.session_state:
        return
    with st.spinner("Initializing...", show_time=True):
        st.session_state.assistants = list_assistants()
        st.session_state.chat_history = []
    st.session_state.initialized = True
    st.session_state.disabled = False
    st.rerun()


def render_chat_message_content(content: Union[str, list, dict, Content]):
    if isinstance(content, str):
        st.markdown(content)
    elif isinstance(content, list):
        for c in content:
            render_chat_message_content(c)
    elif isinstance(content, dict):
        st.json(content)
    else:
        if content.type == "text":
            st.markdown(content.text)


def _make_useage_badges(response_metadata: Dict[str, Any]) -> str:
    model = response_metadata["model"]
    input_token = response_metadata["prompt_eval_count"]
    output_token = response_metadata["eval_count"]
    total_duration = response_metadata["total_duration"]
    badges = f":small[:orange-badge[:material/star: {model}] :blue-badge[input: {input_token}] :blue-badge[output: {output_token}] :gray[({total_duration/1000000000:.1f} seconds)]]"
    return badges


def render_button_to_clipboard(text: str):
    st.html(f"""<button onclick="navigator.clipboard.writeText({text})" stype="">""")


def render_chat_events(events: List[Event]):
    tool_calls: Dict[str, Dict[str, Union[DeltaGenerator, Any]]] = {}

    for event in events:
        if event.message["type"] == "AIMessageChunk":
            badges = _make_useage_badges(event.message["response_metadata"])
            node_expander = st.expander(f"{event.metadata["langgraph_node"]}\u00A0\u00A0\u00A0{badges}", expanded=False)
            with node_expander:
                if "reasoning_content" in event.message["additional_kwargs"]:
                    with st.expander("Reasoning content", expanded=False, icon="💭"):
                        st.markdown(event.message["additional_kwargs"]["reasoning_content"])
                if event.message["content"]:
                    with st.expander("Content", expanded=False, icon="✨"):
                        st.markdown(event.message["content"])
                if "tool_calls" in event.message:
                    for tool_call in event.message["tool_calls"]:
                        placeholder = st.empty()
                        tool_calls[tool_call["id"]] = dict(
                            placeholder=placeholder,
                            tool_call=tool_call
                        )
                        with placeholder:
                            with st.expander(f"Tool call :gray[{tool_call["name"]}]", icon="🔨", expanded=False):
                                st.json(tool_call)
        elif event.message["type"] == "tool":
            tool_call = tool_calls[event.message["tool_call_id"]]
            placeholder: DeltaGenerator = tool_call["placeholder"]
            with placeholder:
                color = "green" if event.message["status"] == "success" else "red"
                with st.expander(f"Tool call :gray[{event.message["name"]}] :{color}[{event.message["status"]}]", icon="🔨", expanded=False):
                    st.json(event.message | {"tool_call_args": tool_call["tool_call"]["args"]})


def render_chat_message(message: Message):
    render_chat_message_content(message.content)


def render_chat(chat: Chat):
    with st.chat_message(chat.message.type):
        if chat.events and st.session_state.debug_mode:
            latency = chat.metadata["latency"]
            with st.expander(f"Chat Events :small[:gray[({latency:.1f} seconds)]]", expanded=False):
                render_chat_events(chat.events)
        render_chat_message(chat.message)


def render_chat_history(history: List[Chat]):
    for chat in history:
        render_chat(chat)


class MyStreamingEventHandler(StreamingEventHandler):
    started_at: float | None = None
    container: DeltaGenerator | None = None
    event_status: StatusContainer | None = None
    event_status_container: DeltaGenerator | None = None
    node_expander: StatusContainer | None = None
    
    reasoning_status: StatusContainer | None = None
    reasoning_content_placeholder: DeltaGenerator | None = None
    content_status: StatusContainer | None = None
    content_placeholder: DeltaGenerator = None
    tool_calls: Dict[str, Union[StatusContainer, Any]] = {}

    def on_start(self):
        super().on_start()
        self.started_at = time.time()
        self.container = st.chat_message("ai")
        self.event_status = self.container.status("Starting...", expanded=st.session_state.verbose)
        self.event_status_container = self.event_status.container()

    def on_model_start(self, event):
        super().on_model_start(event)
        if self.node_expander:
            self.node_expander.update(expanded=False)
        self.event_status.update(label=f"{event.metadata["langgraph_node"]} :small[:gray[({time.time() - self.started_at:.1f} seconds)]]")
        with self.event_status_container:
            self.node_expander = st.status(event.metadata["langgraph_node"], expanded=True)
    
    def on_event(self, event):
        super().on_event(event)
        self.event_status.update(label=f"{event.metadata["langgraph_node"]} :small[:gray[({time.time() - self.started_at:.1f} seconds)]]")

    def on_model_end(self, event):
        super().on_model_end(event)
        if self.node_expander:
            badges = _make_useage_badges(event.message["response_metadata"])
            self.node_expander.update(label=f"{event.metadata["langgraph_node"]}\u00A0\u00A0\u00A0{badges}", state="complete")
    
    def on_reasoning_content_start(self, event):
        super().on_reasoning_content_start(event)
        self.reasoning_status = self.node_expander.status("💭 Rasioning content", expanded=True)
        self.reasoning_content_placeholder = self.reasoning_status.empty()
    
    def on_reasoning_content_stream(self, event):
        super().on_reasoning_content_stream(event)
        self.reasoning_content_placeholder.markdown(self.state.reasoning_content + "▌")

    def on_reasoning_content_end(self, event):
        super().on_reasoning_content_end(event)
        self.reasoning_content_placeholder.markdown(self.state.reasoning_content)
        self.reasoning_status.update(state="complete", expanded=False)
    
    def on_content_start(self, event):
        super().on_content_start(event)
        self.content_status = self.node_expander.status("✨ Content", expanded=True)
        self.content_placeholder = self.content_status.empty()
    
    def on_content_stream(self, event):
        super().on_content_stream(event)
        self.content_placeholder.markdown(self.state.content + "▌")

    def on_content_end(self, event):
        super().on_content_end(event)
        self.content_placeholder.markdown(self.state.content)
        self.content_status.update(state="complete", expanded=False)

    def on_tool_call(self, event, tool_call):
        super().on_tool_call(event, tool_call)
        status = self.node_expander.status(f"🔨 Tool call :gray[{tool_call["name"]}]", expanded=True)
        placeholder = status.json(tool_call)
        self.tool_calls[tool_call["id"]] = dict(
            status=status,
            placeholder=placeholder,
            tool_call=tool_call
        )

    def on_tool_call_result(self, event):
        super().on_tool_call_result(event)
        tool_call = self.tool_calls[event.message["tool_call_id"]]
        status: StatusContainer = tool_call["status"]
        placeholder: DeltaGenerator = tool_call["placeholder"]
        placeholder.json(event.message | {"tool_call_args": tool_call["tool_call"]["args"]})
        color = "green" if event.message["status"] == "success" else "red"
        status.update(label=f"🔨 Tool call :gray[{event.message["name"]}] :{color}[{event.message["status"]}]", state="complete", expanded=False)


def render_components():
    render_chat_history(st.session_state.chat_history)
    
    def _on_chat_input():
        st.session_state.disabled = True

    if prompt := st.chat_input(on_submit=_on_chat_input, disabled=st.session_state.disabled):
        try:
            chat_request = Chat(
                message=Message(
                    type="human", 
                    content=[Content(type="text", text=prompt)]
                ), 
                metadata={
                    "created_at": time.time()
                }
            )
            render_chat(chat_request)
            st.session_state.chat_history.append(chat_request)

            # 최근 100번의 대화 메시지만 입력
            messages: Iterator[Message] = map(lambda chat: chat.message, st.session_state.chat_history[-100:])
            messages = list(map(lambda message: message.model_dump(), messages))
            stream = run_stream_messages(
                assistant_id=st.session_state.assistant["assistant_id"], 
                messages=messages
            )
            handler = MyStreamingEventHandler()
            handler.run(stream)

            chat_response = Chat(
                message=Message(
                    type="ai",
                    content=handler.state.events[-1].message["content"]
                ),
                events=handler.state.events,
                metadata={
                    "created_at": time.time(),
                    "latency": time.time() - chat_request.metadata["created_at"]
                }
            )
            st.session_state.chat_history.append(chat_response)
        finally:
            st.session_state.disabled = False
            st.rerun()


def render_sidebar():
    with st.sidebar:
        st.title("JAY AI Chat")
        default_index = 0
        for i, assistant in enumerate(st.session_state.assistants):
            if assistant["graph_id"] == "supervisor":
                default_index = i
        st.session_state.assistant = st.selectbox(
            label="Selected assistant",
            options=st.session_state.assistants,
            format_func=lambda item: item["graph_id"],
            index=default_index,
            disabled=st.session_state.disabled
        )
        st.session_state.debug_mode = st.toggle(
            "Debug Mode", value=True, disabled=st.session_state.disabled
        )
        st.session_state.verbose = st.toggle(
            "Verbose", value=True, disabled=st.session_state.disabled
        )


def render():
    st.set_page_config(page_title="Jay AI Chat", layout="centered")
    initialize()
    if "initialized" in st.session_state:
        render_sidebar()
        render_components()

render()
