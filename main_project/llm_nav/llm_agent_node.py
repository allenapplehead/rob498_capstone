#!/usr/bin/env python3
"""
llm_agent_node.py
=================
ROS2 node that provides a Tkinter chat GUI for natural-language drone control.

The user types a command such as "fly to the apple". The LLM (via OpenRouter)
interprets the command and calls one or more tools:

  navigate_to(label)         – look up label in semantic map, publish goal
  list_objects()             – return what the drone can currently see
  add_detection_class(label) – tell YOLO detector to start looking for label

The node relies on yolo_detector.py publishing /semantic_map and on
fast_motion_planner.py (or motion_planner.py) accepting /motion_planner/goal.

Subscriptions
-------------
  /semantic_map                  (std_msgs/String)       JSON object map
  mavros/local_position/pose     (geometry_msgs/PoseStamped)  Drone position

Publications
------------
  /motion_planner/goal           (geometry_msgs/PoseStamped)  Navigation goal
  /yolo_detector/set_classes     (std_msgs/String)       JSON list of classes
  /llm_agent/status              (std_msgs/String)       Status text

Parameters
----------
  goal_z_offset  float  Add this to the detected object Z for the goal. Default: 0.0

Usage
-----
  ros2 run jinglers llm_agent_node.py

Requirements
------------
  pip install openai python-dotenv
  OPENROUTER_API_KEY must be set in .env or environment.
"""

import json
import queue
import sys
import threading
import tkinter as tk
from tkinter import scrolledtext
from typing import Dict, List, Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseStamped, Quaternion
from std_msgs.msg import String

# Import from sibling module (same package directory)
import os as _os
_here = _os.path.dirname(_os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from agent_utils import LLMClient, DRONE_TOOLS  # noqa: E402


# ===========================================================================
# Tkinter GUI
# ===========================================================================

class ChatGUI:
    """
    Simple Tkinter chat window.

    Runs in its own daemon thread.  GUI events (user submitting a message) are
    pushed onto `event_queue` so the ROS2 spin thread can process them without
    blocking.
    """

    def __init__(self, event_queue: queue.Queue):
        self._q = event_queue
        self._root = tk.Tk()
        self._root.title('Jingler Bot — LLM Drone Agent')
        self._root.resizable(True, True)
        self._build()

    def _build(self) -> None:
        self._root.columnconfigure(0, weight=1)
        self._root.rowconfigure(0, weight=1)

        frame = tk.Frame(self._root)
        frame.grid(row=0, column=0, sticky='nsew', padx=8, pady=8)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        # Chat log
        self._log = scrolledtext.ScrolledText(
            frame, state='disabled', wrap=tk.WORD,
            width=55, height=22, font=('Helvetica', 11),
        )
        self._log.grid(row=0, column=0, columnspan=2, sticky='nsew', pady=(0, 6))
        self._log.tag_config('user',   foreground='#1a73e8', font=('Helvetica', 11, 'bold'))
        self._log.tag_config('agent',  foreground='#202124')
        self._log.tag_config('tool',   foreground='#7b4f9e', font=('Helvetica', 10, 'italic'))
        self._log.tag_config('status', foreground='#888888', font=('Helvetica', 9, 'italic'))
        self._log.tag_config('error',  foreground='#c5221f')

        # Input row
        self._entry = tk.Entry(frame, font=('Helvetica', 11))
        self._entry.grid(row=1, column=0, sticky='ew', padx=(0, 6))
        self._entry.bind('<Return>', self._on_submit)

        self._send_btn = tk.Button(
            frame, text='Send', font=('Helvetica', 11),
            command=self._on_submit, width=8,
        )
        self._send_btn.grid(row=1, column=1, sticky='e')

    def _on_submit(self, _event=None) -> None:
        text = self._entry.get().strip()
        if not text:
            return
        self._entry.delete(0, tk.END)
        self.append(f'You: {text}\n', tag='user')
        self._q.put(('user_message', text))

    def set_input_enabled(self, enabled: bool) -> None:
        """Thread-safe enable/disable of the input row."""
        state = 'normal' if enabled else 'disabled'
        self._root.after(0, lambda: (
            self._entry.configure(state=state),
            self._send_btn.configure(state=state),
        ))

    def append(self, text: str, tag: str = 'agent') -> None:
        """Thread-safe append to chat log."""
        def _do():
            self._log.configure(state='normal')
            self._log.insert(tk.END, text, tag)
            self._log.see(tk.END)
            self._log.configure(state='disabled')
        self._root.after(0, _do)

    def run(self) -> None:
        self._root.mainloop()


# ===========================================================================
# ROS2 Node
# ===========================================================================

SYSTEM_PROMPT_TEMPLATE = """\
You are an autonomous drone assistant, called Jingler Bot.  You control a real flying drone.

CRITICAL: You MUST call a tool to take any action. Saying "Navigating to X" or
"I will fly to X" without calling navigate_to or navigate_to_position does nothing —
the drone will NOT move. Never describe an action without calling the tool for it.


Current objects detected in the scene:
{semantic_map_text}

Drone position: ({drone_x:.2f}, {drone_y:.2f}, {drone_z:.2f}) metres

Planning volume (hard limits — reject any coordinate outside these):
  X: {xmin:.1f} → {xmax:.1f} m,  Y: {ymin:.1f} → {ymax:.1f} m,  Z: {zmin:.1f} → {zmax:.1f} m

Rules:
- To navigate, call navigate_to(label) with the exact label from the object list.
- To navigate to a specific coordinate, call navigate_to_position(x, y, z).
- For multi-step routes (e.g. "go to apple then chair"), call navigate_to for EVERY
  destination in a SINGLE response — do not pause between them. The queue handles
  sequencing; each leg starts automatically when the previous one finishes.
- BEFORE calling navigate_to_position, verify the coordinate is inside the planning
  volume above. If it is outside, refuse and explain why without calling any tool.
- If an object is not in the list, call add_detection_class(label) and then navigate_to.
- If the user asks what is visible, call list_objects().
- If the user asks where the drone is or its current position, call get_drone_position() — do NOT guess from context.
- Keep replies concise.
- IMPORTANT: navigate_to and navigate_to_position only DISPATCH the goal — the drone
  has NOT arrived yet when the tool returns. Never say the drone has arrived or reached
  the destination. Only say the goal was sent and the drone is on its way.

AGAIN, SUPER CRITICAL: You MUST call a tool to take any action. Saying "Navigating to X" or
"I will fly to X" without calling navigate_to or navigate_to_position does nothing —
the drone will NOT move. Never describe an action without calling the tool for it.
"""


class LLMAgentNode(Node):

    def __init__(self, gui: ChatGUI, event_queue: queue.Queue):
        super().__init__('llm_agent')
        self._gui = gui
        self._q   = event_queue

        # ---- Parameters ----
        self.declare_parameter('goal_z_offset',   0.0)
        self.declare_parameter('planning_bounds', [-5.0, 5.0, -5.0, 5.0, 0.0, 3.0])
        self._z_offset       = self.get_parameter('goal_z_offset').value
        self._planning_bounds = self.get_parameter('planning_bounds').value

        # ---- LLM client ----
        try:
            self._llm = LLMClient()
        except EnvironmentError as e:
            self.get_logger().error(str(e))
            self._llm = None

        # ---- Shared state ----
        self._lock          = threading.Lock()
        self._semantic_map: Dict[str, Optional[List[float]]] = {}
        self._drone_pose:   Optional[PoseStamped] = None
        self._conversation: List[Dict] = []   # rolling message history

        # ---- Goal queue (multi-step navigation) ----
        self._goal_queue:    List[tuple] = []   # list of (label, x, y, z)
        self._current_goal:  Optional[tuple] = None  # (x, y, z) currently active
        self._nav_active:    bool = False

        # ---- QoS ----
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ---- Subscribers ----
        self.create_subscription(String,      '/semantic_map',              self._map_cb,    reliable_qos)
        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self._pose_cb,   sensor_qos)
        self.create_subscription(String,      '/motion_planner/status',     self._status_cb, reliable_qos)

        # ---- Publishers ----
        self._pub_goal    = self.create_publisher(PoseStamped, '/motion_planner/goal',       10)
        self._pub_classes = self.create_publisher(String,      '/yolo_detector/set_classes', 10)
        self._pub_status  = self.create_publisher(String,      '/llm_agent/status',          10)

        # ---- Event timer (polls the GUI queue) ----
        self.create_timer(0.05, self._poll_queue)

        self.get_logger().info('LLMAgentNode ready.')

    # ------------------------------------------------------------------
    # ROS2 callbacks
    # ------------------------------------------------------------------

    def _map_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self._lock:
                self._semantic_map = data
        except json.JSONDecodeError:
            pass

    def _pose_cb(self, msg: PoseStamped) -> None:
        with self._lock:
            self._drone_pose = msg

    # ------------------------------------------------------------------
    # GUI event pump
    # ------------------------------------------------------------------

    def _poll_queue(self) -> None:
        try:
            event, payload = self._q.get_nowait()
        except queue.Empty:
            return
        if event == 'user_message':
            threading.Thread(target=self._handle_message, args=(payload,), daemon=True).start()

    # ------------------------------------------------------------------
    # LLM conversation
    # ------------------------------------------------------------------

    def _handle_message(self, user_text: str) -> None:
        self._gui.set_input_enabled(False)
        try:
            self._handle_message_inner(user_text)
        finally:
            # Keep input locked if the drone is still navigating —
            # _status_cb will re-enable it when DONE is received.
            with self._lock:
                nav_active = self._nav_active
            if not nav_active:
                self._gui.set_input_enabled(True)

    def _handle_message_inner(self, user_text: str) -> None:
        if self._llm is None:
            self._gui.append('Agent: LLM client not initialised (check OPENROUTER_API_KEY).\n', 'error')
            return

        self._set_status('Calling LLM…')

        with self._lock:
            sem_map = dict(self._semantic_map)
            pose    = self._drone_pose

        system_prompt = self._build_system_prompt(sem_map, pose)
        messages = (
            [{"role": "system", "content": system_prompt}]
            + self._conversation[-10:]
            + [{"role": "user", "content": user_text}]
        )

        NAV_KEYWORDS = ('navigating to', 'flying to', 'on its way', 'en route', 'moving to')
        NAV_TOOLS    = ('navigate_to', 'navigate_to_position')
        nav_tool_called = False   # did a nav tool fire at any point this message?

        MAX_ROUNDS = 12
        for round_idx in range(MAX_ROUNDS):
            # Force a tool call on the first round so the model can't skip straight to text.
            # After that, "auto" lets it decide when to stop.
            tool_choice = "required" if round_idx == 0 else "auto"
            try:
                completion = self._llm.chat_with_tools(messages, DRONE_TOOLS, tool_choice)
            except Exception as e:
                self._gui.append(f'Agent: LLM error — {e}\n', 'error')
                self._set_status(f'LLM error: {e}')
                return

            tool_calls     = self._llm.extract_tool_calls(completion)
            assistant_text = self._llm.get_text_reply(completion) or ''

            if not tool_calls:
                lowered = assistant_text.lower()
                is_nav_text = any(w in lowered for w in NAV_KEYWORDS)

                if is_nav_text and not nav_tool_called:
                    # Model described navigation without ever calling a tool — correct it
                    self._gui.append(
                        '[WARN] Model described navigation without calling a tool — retrying...\n',
                        'error',
                    )
                    messages.append({"role": "assistant", "content": assistant_text})
                    messages.append({"role": "user", "content":
                        "ERROR: you described navigation in text but did not call a tool. "
                        "The drone did NOT move. You MUST call navigate_to or "
                        "navigate_to_position RIGHT NOW to actually move the drone."})
                    continue  # retry this round

                # Either no nav intent, or nav tools already ran — show text and finish
                if assistant_text and not (is_nav_text and nav_tool_called):
                    self._gui.append(f'Agent: {assistant_text}\n', 'agent')

                self._conversation.append({"role": "user",      "content": user_text})
                self._conversation.append({"role": "assistant",  "content": assistant_text})
                self._gui.append('\n', 'agent')
                break

            # Track whether a nav tool fired this round
            if any(tc['name'] in NAV_TOOLS for tc in tool_calls):
                nav_tool_called = True

            # Show any non-nav assistant text that accompanied the tool calls
            if assistant_text:
                lowered = assistant_text.lower()
                if not any(w in lowered for w in NAV_KEYWORDS):
                    self._gui.append(f'Agent: {assistant_text}\n', 'agent')

            # Append assistant turn (with tool calls) to messages
            messages.append({
                "role":    "assistant",
                "content": assistant_text or None,
                "tool_calls": [
                    {
                        "id":   tc["id"],
                        "type": "function",
                        "function": {
                            "name":      tc["name"],
                            "arguments": json.dumps(tc["arguments"]),
                        },
                    }
                    for tc in tool_calls
                ],
            })

            # Execute tools and append results
            for tc in tool_calls:
                reply = self._execute_tool(tc['name'], tc['arguments'])
                self._gui.append(f'[tool] {tc["name"]}({tc["arguments"]}) → {reply}\n', 'tool')
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "content":      reply,
                })
        else:
            self._gui.append('[WARN] Hit MAX_ROUNDS limit — stopping.\n', 'error')

        self._set_status('Ready.')

    # ------------------------------------------------------------------
    # Tool executor
    # ------------------------------------------------------------------

    def _execute_tool(self, name: str, args: Dict) -> str:
        if name == 'navigate_to':
            return self._tool_navigate_to(args.get('label', ''))
        if name == 'navigate_to_position':
            return self._tool_navigate_to_position(
                args.get('x', 0.0), args.get('y', 0.0), args.get('z', 1.0)
            )
        if name == 'list_objects':
            return self._tool_list_objects()
        if name == 'get_drone_position':
            return self._tool_get_drone_position()
        if name == 'add_detection_class':
            return self._tool_add_class(args.get('label', ''))
        return f'Unknown tool: {name}'

    def _tool_navigate_to(self, label: str) -> str:
        with self._lock:
            sem_map = dict(self._semantic_map)

        if label not in sem_map:
            return (
                f"'{label}' is not in the semantic map. "
                "Call add_detection_class(label) to start looking for it."
            )

        entry = sem_map[label]
        if entry is None or not isinstance(entry, list) or len(entry) < 3 or entry[2] is None:
            return f"'{label}' detected but 3-D position unknown (no depth data yet)."

        x = float(entry[0])
        y = float(entry[1])
        z = float(entry[2]) + self._z_offset

        with self._lock:
            already_busy = self._nav_active or bool(self._goal_queue)
            self._goal_queue.append((label, x, y, z))
            leg_number = len(self._goal_queue) + (1 if self._nav_active else 0)

        self._try_dispatch_next()

        if not already_busy:
            reply = f"Dispatched leg 1 — flying to '{label}' at ({x:.2f}, {y:.2f}, {z:.2f}) m."
        else:
            reply = f"Queued '{label}' at ({x:.2f}, {y:.2f}, {z:.2f}) m as leg {leg_number}."
        self._set_status(reply)
        return reply

    def _try_dispatch_next(self) -> None:
        """Send the next queued goal if the drone is not currently navigating."""
        with self._lock:
            if self._nav_active or not self._goal_queue:
                return
            label, x, y, z = self._goal_queue.pop(0)
            self._current_goal = (x, y, z)
            self._nav_active   = True

        goal = PoseStamped()
        goal.header.stamp    = self.get_clock().now().to_msg()
        goal.header.frame_id = 'map'
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.position.z = z
        goal.pose.orientation = Quaternion(w=1.0)
        self._pub_goal.publish(goal)
        self.get_logger().info(f"Dispatched goal: '{label}' → ({x:.2f}, {y:.2f}, {z:.2f})")

    def _status_cb(self, msg: String) -> None:
        """Listen to the motion planner status and dispatch the next queued goal on completion."""
        if not msg.data.startswith('DONE'):
            # Suppress per-waypoint chatter; show planning info and first executing line only
            if 'Waypoint reached' not in msg.data:
                self._gui.append(f'  [{msg.data}]\n', 'status')
            return
        with self._lock:
            if not self._nav_active:
                return
            self._nav_active   = False
            self._current_goal = None
        self.get_logger().info(f'Motion planner reported DONE. Checking queue...')
        self._gui.append('Agent: Goal reached.\n', 'agent')
        self._try_dispatch_next()
        # Re-enable input only if no more goals are being dispatched
        with self._lock:
            still_navigating = self._nav_active
        if not still_navigating:
            self._gui.set_input_enabled(True)

    def _tool_navigate_to_position(self, x: float, y: float, z: float) -> str:
        x, y, z = float(x), float(y), float(z)
        with self._lock:
            already_busy = self._nav_active or bool(self._goal_queue)
            self._goal_queue.append(('position', x, y, z))
            leg_number = len(self._goal_queue) + (1 if self._nav_active else 0)
        self._try_dispatch_next()
        if not already_busy:
            reply = f"Dispatched leg 1 — flying to ({x:.2f}, {y:.2f}, {z:.2f}) m."
        else:
            reply = f"Queued ({x:.2f}, {y:.2f}, {z:.2f}) m as leg {leg_number}."
        self._set_status(reply)
        return reply

    def _tool_get_drone_position(self) -> str:
        with self._lock:
            pose = self._drone_pose
        if pose is None:
            return 'Drone position unavailable (no pose received yet).'
        p = pose.pose.position
        return f'Drone is currently at ({p.x:.2f}, {p.y:.2f}, {p.z:.2f}) m.'

    def _tool_list_objects(self) -> str:
        with self._lock:
            sem_map = dict(self._semantic_map)
        if not sem_map:
            return 'No objects detected yet.'
        lines = []
        for label, xyz in sem_map.items():
            if xyz and len(xyz) >= 3 and xyz[2] is not None:
                lines.append(f'  {label}: ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m')
            else:
                lines.append(f'  {label}: position unknown (no depth)')
        return 'Objects in scene:\n' + '\n'.join(lines)

    def _tool_add_class(self, label: str) -> str:
        with self._lock:
            classes = list(set(list(self._semantic_map.keys()) + [label]))
        msg = String()
        msg.data = json.dumps(classes)
        self._pub_classes.publish(msg)
        return f"Added '{label}' to detection classes: {classes}"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_system_prompt(self, sem_map: Dict, pose: Optional[PoseStamped]) -> str:
        if sem_map:
            lines = []
            for label, xyz in sem_map.items():
                if xyz and len(xyz) >= 3 and xyz[2] is not None:
                    lines.append(f'  - {label}: ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m')
                else:
                    lines.append(f'  - {label}: position unknown')
            map_text = '\n'.join(lines)
        else:
            map_text = '  (none detected yet)'

        if pose:
            dx = pose.pose.position.x
            dy = pose.pose.position.y
            dz = pose.pose.position.z
        else:
            dx = dy = dz = 0.0

        b = self._planning_bounds   # [xmin, xmax, ymin, ymax, zmin, zmax]
        return SYSTEM_PROMPT_TEMPLATE.format(
            semantic_map_text=map_text,
            drone_x=dx, drone_y=dy, drone_z=dz,
            xmin=b[0], xmax=b[1],
            ymin=b[2], ymax=b[3],
            zmin=b[4], zmax=b[5],
        )

    def _set_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self._pub_status.publish(msg)


# ===========================================================================
# Entry point
# ===========================================================================

def main(args=None):
    rclpy.init(args=args)

    event_queue = queue.Queue()
    gui = ChatGUI(event_queue)

    node = LLMAgentNode(gui, event_queue)

    # Tkinter MUST run on the main thread; ROS2 spins in a daemon thread
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    try:
        gui.run()  # blocks until window is closed
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
