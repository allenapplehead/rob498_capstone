"""
agent_utils.py
==============
LLM API client for the drone LLM agent.

Wraps the OpenRouter API (OpenAI-compatible) and provides helpers for
tool-calling conversations.  Intentionally standalone — does not import
from vlm_utils.py.

Requirements
------------
  pip install openai python-dotenv
  OPENROUTER_API_KEY must be set in a .env file or environment variable.
"""

import json
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI


class LLMClient:
    """
    Thin wrapper around the OpenRouter API for tool-calling conversations.

    Usage
    -----
    client = LLMClient()

    # Plain text chat
    reply = client.chat([{"role": "user", "content": "Hello!"}])

    # Chat with tool definitions
    completion = client.chat_with_tools(messages, tools)
    tool_calls = client.extract_tool_calls(completion)
    for tc in tool_calls:
        print(tc["name"], tc["arguments"])
    """

    # nvidia/nemotron-3-super-120b-a12b:free is good
    def __init__(self, model: str = "google/gemini-2.0-flash-001"):
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENROUTER_API_KEY not set. Add it to your .env file."
            )
        self._client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        self.model = model

    # ------------------------------------------------------------------
    # Core calls
    # ------------------------------------------------------------------

    def chat_with_tools(
        self,
        messages: List[Dict],
        tools: List[Dict],
        tool_choice: str = "auto",
    ) -> Any:
        """
        Send messages with tool definitions and return the raw completion.

        Parameters
        ----------
        messages    : list of OpenAI-format message dicts
        tools       : list of OpenAI-format tool dicts (type="function")
        tool_choice : "auto" | "required" — "required" forces at least one tool call
        """
        return self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
        )

    def chat(self, messages: List[Dict]) -> str:
        """
        Plain text conversation (no tools).  Returns the assistant's reply
        as a string.
        """
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return completion.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Tool-call helpers
    # ------------------------------------------------------------------

    def extract_tool_calls(self, completion) -> List[Dict[str, Any]]:
        """
        Extract tool calls from a completion.

        Returns
        -------
        list of {"name": str, "arguments": dict, "id": str}
        Empty list if the model replied with plain text instead.
        """
        msg = completion.choices[0].message
        if not msg.tool_calls:
            return []
        result = []
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}
            result.append({
                "id":        tc.id,
                "name":      tc.function.name,
                "arguments": args,
            })
        return result

    def get_text_reply(self, completion) -> Optional[str]:
        """Return the plain-text content of a completion (may be None if
        the model only emitted tool calls)."""
        return completion.choices[0].message.content


# ------------------------------------------------------------------
# Tool definition helpers
# ------------------------------------------------------------------

def make_tool(name: str, description: str, parameters: Dict) -> Dict:
    """Convenience builder for an OpenAI-format tool definition."""
    return {
        "type": "function",
        "function": {
            "name":        name,
            "description": description,
            "parameters":  parameters,
        },
    }


# Pre-built tool definitions used by llm_agent_node.py
DRONE_TOOLS = [
    make_tool(
        name="navigate_to",
        description=(
            "Fly the drone to a detected object in the scene. "
            "Use list_objects() first if you are unsure what is visible."
        ),
        parameters={
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "The object label to navigate to (e.g. 'apple', 'person').",
                }
            },
            "required": ["label"],
        },
    ),
    make_tool(
        name="list_objects",
        description="Return a list of all objects currently visible in the semantic map with their 3-D positions.",
        parameters={"type": "object", "properties": {}},
    ),
    make_tool(
        name="navigate_to_position",
        description=(
            "Fly the drone to an explicit 3-D world coordinate (x, y, z) in metres. "
            "Use this when the user gives a specific position or says 'go to the origin', "
            "'return home', 'go to (x, y, z)', etc. "
            "The origin/home position is (0, 0, 1)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "X coordinate in metres."},
                "y": {"type": "number", "description": "Y coordinate in metres."},
                "z": {"type": "number", "description": "Z (altitude) coordinate in metres."},
            },
            "required": ["x", "y", "z"],
        },
    ),
    make_tool(
        name="get_drone_position",
        description=(
            "Return the drone's current live position in metres. "
            "Call this whenever the user asks where the drone is, its current location, or its coordinates."
        ),
        parameters={"type": "object", "properties": {}},
    ),
    make_tool(
        name="add_detection_class",
        description=(
            "Tell the YOLO detector to start looking for a new object class. "
            "Call this when navigate_to fails because the object is not yet in the map."
        ),
        parameters={
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "The object class name to add (e.g. 'apple').",
                }
            },
            "required": ["label"],
        },
    ),
]
