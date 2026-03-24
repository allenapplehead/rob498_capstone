#!/usr/bin/env python3
# Copyright (c) 2024 ROB498 Capstone Team. All rights reserved.
# SPDX-License-Identifier: MIT
"""
test_llm_pipeline.py
====================
Standalone end-to-end test for the LLM navigation pipeline (no ROS2 required).

Fakes a semantic map (object labels → 3-D world positions) and a drone
position, then lets you interact with the LLM agent exactly as
``llm_agent_node.py`` does.  When the LLM calls ``navigate_to(label)`` the
script runs the real VoxelAStarPlanner and saves a matplotlib 3-D PNG showing
the planned path.

Usage
-----
  # Interactive REPL
  python3 test_llm_pipeline.py

  # Single query (CI-friendly)
  python3 test_llm_pipeline.py --query "navigate to the apple"

  # No obstacles (clean visualisation)
  python3 test_llm_pipeline.py --no-obstacles --query "fly to the bottle"

  # Change output directory for PNGs
  python3 test_llm_pipeline.py --output /tmp --query "go to the chair"

Prerequisites
-------------
  OPENROUTER_API_KEY must be set in a .env file or environment variable.
  pip install openai python-dotenv matplotlib numpy
"""

import argparse
import datetime
import json
import os
import sys
import types as _types

# ---------------------------------------------------------------------------
# Stub out ROS2 so fast_motion_planner can be imported without a ROS2 install
# (same technique as test_fast_motion_planner.py)
# ---------------------------------------------------------------------------

def _make_dummy(name):
    mod = _types.ModuleType(name)
    mod.__getattr__ = lambda n: (lambda *a, **kw: None)
    return mod


for _pkg in [
    'rclpy', 'rclpy.node', 'rclpy.qos',
    'geometry_msgs', 'geometry_msgs.msg',
    'nav_msgs',      'nav_msgs.msg',
    'std_msgs',      'std_msgs.msg',
]:
    if _pkg not in sys.modules:
        sys.modules[_pkg] = _make_dummy(_pkg)

_geo = sys.modules['geometry_msgs.msg']
_geo.PoseArray   = type('PoseArray',   (), {'__init__': lambda s, *a, **k: None})
_geo.PoseStamped = type('PoseStamped', (), {'__init__': lambda s, *a, **k: None})
_geo.Quaternion  = type('Quaternion',  (), {
    '__init__': lambda s: [setattr(s, f, 0.0) for f in ('x', 'y', 'z')]
                          or setattr(s, 'w', 1.0)
})
sys.modules['nav_msgs.msg'].Path   = type('Path',   (), {'__init__': lambda s, *a, **k: None})
sys.modules['std_msgs.msg'].String = type('String', (), {'__init__': lambda s, *a, **k: None})
_qos = sys.modules['rclpy.qos']
_qos.QoSProfile        = type('QoSProfile',        (), {'__init__': lambda s, **k: None})
_qos.ReliabilityPolicy = type('ReliabilityPolicy', (), {'RELIABLE': 1, 'BEST_EFFORT': 2})()
_qos.HistoryPolicy     = type('HistoryPolicy',      (), {'KEEP_LAST': 1})()
sys.modules['rclpy.node'].Node = type('Node', (), {'__init__': lambda s, *a, **k: None})
for _fn in ('init', 'spin', 'shutdown'):
    setattr(sys.modules['rclpy'], _fn, lambda *a, **k: None)

# ---------------------------------------------------------------------------
# Path setup so sibling / parent modules are importable
# ---------------------------------------------------------------------------

_HERE        = os.path.dirname(os.path.abspath(__file__))
_PLANNER_DIR = os.path.join(_HERE, '..', 'motion_planner')

for _p in (_HERE, os.path.normpath(_PLANNER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent_utils import LLMClient, DRONE_TOOLS          # noqa: E402
from fast_motion_planner import VoxelAStarPlanner        # noqa: E402

# ---------------------------------------------------------------------------
# Matplotlib (optional — only needed for visualisation)
# ---------------------------------------------------------------------------

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D               # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    print('[WARN] matplotlib not found — path visualisation disabled.')

import numpy as np  # noqa: E402


# ===========================================================================
# Fake environment — edit these to change the test scenario
# ===========================================================================

# Objects in the scene.  None = detected but no 3-D position.
FAKE_SEMANTIC_MAP = {
    "apple":   [1.0, 1.5, 1.0],
    "bottle":  [2.5, 0.5, 1.0],
    "chair":   [3.0, 3.0, 0.5],
    "person":  None,
}

# Drone starts here (x, y, z) in metres
FAKE_DRONE_POS = (0.0, 0.0, 1.0)

# A* planning volume  (xmin, xmax, ymin, ymax, zmin, zmax)
PLANNING_BOUNDS = (-0.5, 4.0, -0.5, 4.0, 0.0, 2.5)
VOXEL_SIZE      = 0.1
SAFETY_MARGIN   = 0.2

# System prompt template (mirrors llm_agent_node.py)
_SYSTEM_PROMPT = """\
You are an autonomous drone assistant.  You control a real flying drone.
Always call the appropriate tool — do not just describe what you would do.

Current objects detected in the scene:
{semantic_map_text}

Drone position: ({drone_x:.2f}, {drone_y:.2f}, {drone_z:.2f}) metres

Planning volume (hard limits — reject any coordinate outside these):
  X: {xmin:.1f} → {xmax:.1f} m,  Y: {ymin:.1f} → {ymax:.1f} m,  Z: {zmin:.1f} → {zmax:.1f} m

Rules:
- To navigate, call navigate_to(label) with the exact label from the object list.
- To navigate to a specific coordinate, call navigate_to_position(x, y, z).
- For multi-step routes (e.g. "go to apple then chair"), call navigate_to once per
  destination in order — the drone will complete each leg before starting the next.
- BEFORE calling navigate_to_position, verify the coordinate is inside the planning
  volume above. If it is outside, refuse and explain why without calling any tool.
- If an object is not in the list, call add_detection_class(label) and inform the user.
- If the user asks what is visible, call list_objects().
- Keep replies concise.
"""


# ===========================================================================
# Fake obstacle builder
# ===========================================================================

def build_fake_obstacles() -> list:
    """
    Dense pillar field spread across the planning volume.
    Each pillar is a 2x2 voxel (0.2 x 0.2 m) column at varying heights.

    Layout (X right, Y up in top-down view, drone at origin):
      - Row of 4 pillars across y at x≈1.0  (first wall between drone and objects)
      - Row of 4 pillars across y at x≈2.0  (mid-field wall)
      - Scattered tall pillars in the back half force the planner to weave
      - A low horizontal barrier at z=0.6-0.8 forces altitude changes
    """
    vs = VOXEL_SIZE

    # (cx, cy, z_bottom, z_top)
    pillar_specs = [
        # --- first wall (x ≈ 1.0) ---
        (1.0, 0.4,  0.1, 1.8),
        (1.0, 1.0,  0.1, 2.0),
        (1.0, 1.8,  0.1, 1.5),
        (1.0, 2.6,  0.1, 1.8),
        # --- mid wall (x ≈ 2.0) ---
        (2.0, 0.2,  0.1, 1.6),
        (2.0, 1.2,  0.1, 2.2),
        (2.0, 2.0,  0.1, 1.4),
        (2.0, 3.2,  0.1, 1.9),
        # --- back field scatter ---
        (2.6, 0.8,  0.1, 1.3),
        (2.8, 2.5,  0.1, 2.0),
        (3.2, 1.5,  0.1, 1.7),
        (3.4, 0.4,  0.1, 1.2),
        (2.7, 2.4,  0.1, 1.5),
        # --- low horizontal shelf at x=1.5, blocking z=0.6-0.8 ---
        # forces planner to go over or under
        (1.4, 0.6,  0.6, 0.9),
        (1.4, 0.8,  0.6, 0.9),
        (1.4, 1.0,  0.6, 0.9),
        (1.4, 1.2,  0.6, 0.9),
        (1.4, 1.4,  0.6, 0.9),
        (1.4, 1.6,  0.6, 0.9),
    ]

    voxels = []
    for cx, cy, z_lo, z_hi in pillar_specs:
        iz = int(round(z_lo / vs))
        iz_max = int(round(z_hi / vs))
        while iz <= iz_max:
            for dx in (0.0, vs):
                for dy in (0.0, vs):
                    voxels.append((cx + dx, cy + dy, iz * vs))
            iz += 1
    return voxels


# ===========================================================================
# System prompt builder
# ===========================================================================

def build_system_prompt(sem_map: dict, drone_pos: tuple) -> str:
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

    dx, dy, dz = drone_pos
    xmin, xmax, ymin, ymax, zmin, zmax = PLANNING_BOUNDS
    return _SYSTEM_PROMPT.format(
        semantic_map_text=map_text,
        drone_x=dx, drone_y=dy, drone_z=dz,
        xmin=xmin, xmax=xmax,
        ymin=ymin, ymax=ymax,
        zmin=zmin, zmax=zmax,
    )


# ===========================================================================
# Visualisation
# ===========================================================================

def _voxel_faces(cx, cy, cz, h):
    """Six quad faces of a cube centred at (cx, cy, cz) with half-size h."""
    d = h
    v = [
        [cx - d, cy - d, cz - d], [cx + d, cy - d, cz - d],
        [cx + d, cy + d, cz - d], [cx - d, cy + d, cz - d],
        [cx - d, cy - d, cz + d], [cx + d, cy - d, cz + d],
        [cx + d, cy + d, cz + d], [cx - d, cy + d, cz + d],
    ]
    return [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[0], v[3], v[7], v[4]],
        [v[1], v[2], v[6], v[5]],
    ]


def _draw_voxels(ax, pts, half, color, alpha, max_cubes=3000):
    if not pts:
        return
    if len(pts) <= max_cubes:
        faces = []
        for cx, cy, cz in pts:
            faces.extend(_voxel_faces(cx, cy, cz, half))
        ax.add_collection3d(
            Poly3DCollection(faces, alpha=alpha, facecolor=color, edgecolor='none')
        )
    else:
        ox, oy, oz = zip(*pts)
        ax.scatter(ox, oy, oz, c=color, s=2, alpha=alpha * 0.5)


def save_visualization(
    query_text: str,
    label: str,
    drone_pos: tuple,
    goal: tuple,
    raw_path: list,
    short_path: list,
    obstacles: list,
    sem_map: dict,
    output_dir: str,
) -> str:
    """Save a 3-D matplotlib plot of the planned path and return the file path."""
    if not _HAS_MPL:
        return '(matplotlib not available)'

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')

    half = VOXEL_SIZE * 0.5

    # Obstacles
    if obstacles:
        _draw_voxels(ax, obstacles, half, color='firebrick', alpha=0.5)

    # All known object positions (labelled orange stars)
    for obj_label, xyz in sem_map.items():
        if xyz and len(xyz) >= 3 and xyz[2] is not None:
            ax.scatter(*xyz, color='darkorange', s=120, marker='*', zorder=5)
            ax.text(xyz[0], xyz[1], xyz[2] + 0.12, obj_label,
                    fontsize=8, color='darkorange', ha='center')

    # Raw grid path (faint)
    if raw_path and len(raw_path) >= 2:
        rpx, rpy, rpz = zip(*raw_path)
        ax.plot(rpx, rpy, rpz, color='#aaaaff', linewidth=1.0,
                alpha=0.4, label=f'Raw path ({len(raw_path)} wpts)')

    # Shortcut path (solid)
    if short_path and len(short_path) >= 2:
        spx, spy, spz = zip(*short_path)
        ax.plot(spx, spy, spz, 'b-o', linewidth=2.5, markersize=5,
                zorder=5, label=f'Shortcut path ({len(short_path)} wpts)')

    # Start / goal markers
    ax.scatter(*drone_pos, color='limegreen',  s=160, marker='*', zorder=6, label='Drone start')
    ax.scatter(*goal,      color='red',        s=160, marker='*', zorder=6, label=f'Goal: {label}')

    xmin, xmax, ymin, ymax, zmin, zmax = PLANNING_BOUNDS
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(zmin, zmax)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.legend(loc='upper left', fontsize=8)
    ax.set_title(
        f'LLM Nav Pipeline — "{query_text}"\n'
        f'navigate_to("{label}") → goal {goal}',
        fontsize=10,
    )

    ts   = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    safe = label.replace(' ', '_').replace('/', '_')
    path = os.path.join(output_dir, f'llm_nav_{safe}_{ts}.png')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.show()
    return path


# ===========================================================================
# Tool handlers (mirror LLMAgentNode._execute_tool without ROS2)
# ===========================================================================

def handle_navigate_to(
    label: str,
    query_text: str,
    sem_map: dict,
    current_pos: list,      # mutable [x, y, z] — updated in place on success
    planner: 'VoxelAStarPlanner',
    obstacles: list,
    output_dir: str,
) -> str:
    if label not in sem_map:
        return (
            f"'{label}' is not in the semantic map. "
            "Call add_detection_class(label) to start looking for it."
        )
    entry = sem_map[label]
    if entry is None or not isinstance(entry, list) or len(entry) < 3 or entry[2] is None:
        return f"'{label}' detected but 3-D position unknown (no depth data)."

    goal      = (float(entry[0]), float(entry[1]), float(entry[2]))
    drone_pos = tuple(current_pos)

    import time
    t0   = time.perf_counter()
    path = planner.query(drone_pos, goal)
    ms   = (time.perf_counter() - t0) * 1000

    if path is None:
        if planner._to_grid(goal) in planner._blocked:
            return (
                f"Cannot reach '{label}' at {goal} — it is inside or too close to an obstacle "
                f"(within {SAFETY_MARGIN} m safety margin). The object position in the semantic "
                f"map may be inaccurate. Inform the user."
            )
        return f"No collision-free path found to '{label}' at {goal} — space may be enclosed by obstacles."

    short = planner.shortcut(path)
    print(f'  [planner] {len(path)} raw wpts → {len(short)} after shortcut  ({ms:.1f} ms)')

    png = save_visualization(
        query_text=query_text,
        label=label,
        drone_pos=drone_pos,
        goal=goal,
        raw_path=path,
        short_path=short,
        obstacles=obstacles,
        sem_map=sem_map,
        output_dir=output_dir,
    )

    # Advance simulated drone position to the goal for the next leg
    current_pos[0], current_pos[1], current_pos[2] = goal

    return (
        f"Navigating to '{label}' at {goal}. "
        f"Path: {len(short)} waypoints. "
        f"Visualisation saved → {png}"
    )


def handle_navigate_to_position(
    x: float, y: float, z: float,
    query_text: str,
    current_pos: list,
    planner: 'VoxelAStarPlanner',
    obstacles: list,
    sem_map: dict,
    output_dir: str,
) -> str:
    goal      = (float(x), float(y), float(z))
    drone_pos = tuple(current_pos)

    import time
    t0   = time.perf_counter()
    path = planner.query(drone_pos, goal)
    ms   = (time.perf_counter() - t0) * 1000

    if path is None:
        goal_grid = planner._to_grid(goal)
        if planner._grid_bounds is not None:
            ix0, ix1, iy0, iy1, iz0, iz1 = planner._grid_bounds
            gx, gy, gz = goal_grid
            if not (ix0 <= gx <= ix1 and iy0 <= gy <= iy1 and iz0 <= gz <= iz1):
                return (
                    f"Rejected: position {goal} is outside the planning volume "
                    f"({PLANNING_BOUNDS}). Inform the user and do not retry."
                )
        if goal_grid in planner._blocked:
            return (
                f"Rejected: position {goal} is inside or too close to an obstacle "
                f"(within the {SAFETY_MARGIN} m safety margin). "
                f"Inform the user and suggest a nearby clear position."
            )
        return f"No collision-free path found to {goal} — the space may be completely enclosed by obstacles."

    short = planner.shortcut(path)
    print(f'  [planner] {len(path)} raw wpts → {len(short)} after shortcut  ({ms:.1f} ms)')

    png = save_visualization(
        query_text=query_text,
        label=f'({x:.2f},{y:.2f},{z:.2f})',
        drone_pos=drone_pos,
        goal=goal,
        raw_path=path,
        short_path=short,
        obstacles=obstacles,
        sem_map=sem_map,
        output_dir=output_dir,
    )

    current_pos[0], current_pos[1], current_pos[2] = goal

    return (
        f"Navigating to position {goal}. "
        f"Path: {len(short)} waypoints. "
        f"Visualisation saved → {png}"
    )


def handle_list_objects(sem_map: dict) -> str:
    if not sem_map:
        return 'No objects detected yet.'
    lines = []
    for label, xyz in sem_map.items():
        if xyz and len(xyz) >= 3 and xyz[2] is not None:
            lines.append(f'  {label}: ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m')
        else:
            lines.append(f'  {label}: position unknown (no depth)')
    return 'Objects in scene:\n' + '\n'.join(lines)


def handle_add_detection_class(label: str, sem_map: dict) -> str:
    if label not in sem_map:
        sem_map[label] = None   # real YOLO not running — position stays None
    classes = list(sem_map.keys())
    return (
        f"Added '{label}' to detection classes: {classes}. "
        "(No real YOLO detector running — position remains unknown.)"
    )


def execute_tool(
    name: str,
    args: dict,
    query_text: str,
    sem_map: dict,
    current_pos: list,      # mutable [x, y, z]
    planner: 'VoxelAStarPlanner',
    obstacles: list,
    output_dir: str,
) -> str:
    if name == 'navigate_to':
        return handle_navigate_to(
            args.get('label', ''), query_text,
            sem_map, current_pos, planner, obstacles, output_dir,
        )
    if name == 'navigate_to_position':
        return handle_navigate_to_position(
            args.get('x', 0.0), args.get('y', 0.0), args.get('z', 1.0),
            query_text, current_pos, planner, obstacles, sem_map, output_dir,
        )
    if name == 'list_objects':
        return handle_list_objects(sem_map)
    if name == 'add_detection_class':
        return handle_add_detection_class(args.get('label', ''), sem_map)
    return f'Unknown tool: {name}'


# ===========================================================================
# Single query runner
# ===========================================================================

def run_query(
    query_text: str,
    llm: 'LLMClient',
    sem_map: dict,
    current_pos: list,      # mutable [x, y, z] — updated in place across legs
    planner: 'VoxelAStarPlanner',
    obstacles: list,
    conversation: list,
    output_dir: str,
) -> None:
    """
    Process one user query through the full LLM + planner pipeline.

    Uses an agentic loop: after each tool call the result is fed back to the
    LLM so it can issue the next tool call.  This is necessary because most
    models only emit one tool call per response rather than all at once.
    """
    print(f'\nYou: {query_text}')

    system_prompt = build_system_prompt(sem_map, tuple(current_pos))
    messages = (
        [{"role": "system", "content": system_prompt}]
        + conversation[-10:]
        + [{"role": "user", "content": query_text}]
    )

    MAX_ROUNDS = 12   # safety cap — prevents infinite loops
    for _ in range(MAX_ROUNDS):
        print('Calling LLM...')
        try:
            completion = llm.chat_with_tools(messages, DRONE_TOOLS)
        except Exception as e:
            print(f'[ERROR] LLM call failed: {e}')
            return

        tool_calls = llm.extract_tool_calls(completion)
        agent_text = llm.get_text_reply(completion) or ''

        if agent_text:
            print(f'Jingler Agent: {agent_text}')

        if not tool_calls:
            # LLM is done — record the exchange and stop looping
            conversation.append({"role": "user",      "content": query_text})
            conversation.append({"role": "assistant",  "content": agent_text})
            return

        # Build the assistant turn (with tool calls) to append to messages
        assistant_msg = {
            "role": "assistant",
            "content": agent_text or None,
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
        }
        messages.append(assistant_msg)

        # Execute each tool call and append its result
        for tc in tool_calls:
            print(f'[tool] {tc["name"]}({tc["arguments"]})')
            result = execute_tool(
                tc["name"], tc["arguments"],
                query_text, sem_map, current_pos, planner, obstacles, output_dir,
            )
            print(f'  → {result}')
            messages.append({
                "role":         "tool",
                "tool_call_id": tc["id"],
                "content":      result,
            })

    print('[WARN] Hit MAX_ROUNDS limit — stopping agentic loop.')


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Standalone LLM navigation pipeline test (no ROS2 needed).'
    )
    parser.add_argument(
        '--query', metavar='TEXT',
        help='Single query to run non-interactively, then exit.',
    )
    parser.add_argument(
        '--no-obstacles', action='store_true',
        help='Run with an empty obstacle map (clear path for every goal).',
    )
    parser.add_argument(
        '--output', metavar='DIR', default='.',
        help='Directory to save visualisation PNGs (default: current dir).',
    )
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # --- Build planner -------------------------------------------------------
    obstacles = [] if args.no_obstacles else build_fake_obstacles()
    planner   = VoxelAStarPlanner(
        safety_margin=SAFETY_MARGIN,
        voxel_size=VOXEL_SIZE,
        bounds=PLANNING_BOUNDS,
    )
    planner.update_obstacles(obstacles)
    print(f'Planner ready. Obstacles: {len(obstacles)} voxels, '
          f'blocked cells: {len(planner._blocked)}')

    # --- Mutable copy of the semantic map ------------------------------------
    sem_map = {k: list(v) if v else None for k, v in FAKE_SEMANTIC_MAP.items()}

    print('\nFake semantic map:')
    for label, xyz in sem_map.items():
        pos = f'({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m' if xyz else 'position unknown'
        print(f'  {label}: {pos}')
    # Mutable so multi-leg routes update the simulated drone position between legs
    current_pos = list(FAKE_DRONE_POS)
    print(f'Drone at: {FAKE_DRONE_POS}')

    # --- Init LLM client -----------------------------------------------------
    try:
        llm = LLMClient()
    except EnvironmentError as e:
        print(f'[ERROR] {e}')
        sys.exit(1)

    conversation: list = []

    # --- Single-query or interactive REPL ------------------------------------
    if args.query:
        run_query(
            args.query, llm, sem_map, current_pos,
            planner, obstacles, conversation, args.output,
        )
    else:
        print('\nInteractive mode.  Type a command or "quit" to exit.')
        while True:
            try:
                text = input('\n> ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\nBye.')
                break
            if not text:
                continue
            if text.lower() in ('quit', 'exit', 'q'):
                print('Bye.')
                break
            run_query(
                text, llm, sem_map, current_pos,
                planner, obstacles, conversation, args.output,
            )


if __name__ == '__main__':
    main()
