
from flask import Flask, request, jsonify
from flask_cors import CORS

import heapq
import time
import os
import sys

import numpy as np
import torch

# ==========================================
# PROJECT IMPORTS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from agent.dqn_agent import DQNAgent


app = Flask(__name__)
CORS(app)


# ==========================================
# GRID CONFIGURATION
# ==========================================

ROWS = 5
COLS = 5

DEFAULT_START = (0, 0)
DEFAULT_GOAL = (4, 4)

DEFAULT_OBSTACLES = {
    (1, 1),
    (1, 3),
    (3, 0),
    (3, 1)
}

# DQN was trained on this exact maze.
FREE_CELLS = [
    (r, c)
    for r in range(ROWS)
    for c in range(COLS)
    if (r, c) not in DEFAULT_OBSTACLES
]

CELL_IDS = {
    cell: index
    for index, cell in enumerate(FREE_CELLS)
}

TOTAL_CELLS = len(FREE_CELLS)
STATE_SIZE = 2 + TOTAL_CELLS
ACTION_SIZE = 4

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "dqn_grid_model.pth"
)


# ==========================================
# LOAD TRAINED DQN MODEL
# ==========================================

dqn_agent = None
dqn_model_error = None

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"DQN model not found: {MODEL_PATH}"
        )

    dqn_agent = DQNAgent(STATE_SIZE, ACTION_SIZE)

    model_weights = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    dqn_agent.model.load_state_dict(model_weights)
    dqn_agent.model.eval()
    dqn_agent.epsilon = 0

    print("DQN model loaded successfully!")

except Exception as error:
    dqn_model_error = str(error)
    print("DQN model loading failed:", error)


# ==========================================
# NAVIGATION SESSION
# ==========================================

navigation = {
    "start": DEFAULT_START,
    "goal": DEFAULT_GOAL,
    "obstacles": set(DEFAULT_OBSTACLES),
    "path": [],
    "path_index": 0,
    "visited_nodes": 0,
    "execution_time": 0,
    "running": False,
    "algorithm": "astar",
    "visited_cells": 0
}


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def valid_cell(cell):
    return (
        isinstance(cell, (list, tuple))
        and len(cell) == 2
        and all(
            isinstance(x, int) and not isinstance(x, bool)
            for x in cell
        )
        and 0 <= cell[0] < ROWS
        and 0 <= cell[1] < COLS
    )


def encode_dqn_state(position, visited_mask):
    row, col = position

    features = [
        row / (ROWS - 1),
        col / (COLS - 1)
    ]

    for index in range(TOTAL_CELLS):
        features.append((visited_mask >> index) & 1)

    return np.array(features, dtype=np.float32)


# ==========================================
# A* SEARCH ALGORITHM
# ==========================================

def astar(start, goal, obstacles):

    start_time = time.perf_counter()

    open_list = []

    heapq.heappush(
        open_list,
        (manhattan_distance(start, goal), 0, start)
    )

    came_from = {}
    g_score = {start: 0}
    closed_set = set()
    visited_nodes = 0

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    while open_list:

        _, current_cost, current = heapq.heappop(open_list)

        if current in closed_set:
            continue

        closed_set.add(current)
        visited_nodes += 1

        if current == goal:

            path = [current]

            while current in came_from:
                current = came_from[current]
                path.append(current)

            path.reverse()

            execution_time = (
                time.perf_counter() - start_time
            ) * 1000

            return {
                "path": path,
                "visited_nodes": visited_nodes,
                "execution_time": round(execution_time, 4)
            }

        row, col = current

        for dr, dc in directions:

            neighbor = (row + dr, col + dc)

            if not (
                0 <= neighbor[0] < ROWS
                and 0 <= neighbor[1] < COLS
            ):
                continue

            if neighbor in obstacles:
                continue

            if neighbor in closed_set:
                continue

            tentative_g = current_cost + 1

            if tentative_g < g_score.get(
                neighbor, float("inf")
            ):

                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                f_score = (
                    tentative_g
                    + manhattan_distance(neighbor, goal)
                )

                heapq.heappush(
                    open_list,
                    (f_score, tentative_g, neighbor)
                )

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "path": [],
        "visited_nodes": visited_nodes,
        "execution_time": round(execution_time, 4)
    }


# ==========================================
# DQN NAVIGATION
# ==========================================

def dqn_plan():

    if dqn_agent is None:
        return {
            "success": False,
            "message": "DQN model is not available.",
            "error": dqn_model_error
        }

    start_time = time.perf_counter()

    position = DEFAULT_START
    goal = DEFAULT_GOAL

    visited_mask = 0

    start_id = CELL_IDS[position]
    visited_mask |= (1 << start_id)

    path = [position]

    done = False
    max_steps = 100

    for step in range(max_steps):

        state = encode_dqn_state(
            position,
            visited_mask
        )

        action = dqn_agent.choose_action(state)

        row, col = position

        if action == 0:
            row -= 1
        elif action == 1:
            row += 1
        elif action == 2:
            col -= 1
        elif action == 3:
            col += 1

        next_position = (row, col)

        # Prevent movement outside the grid.
        if not (
            0 <= row < ROWS
            and 0 <= col < COLS
        ):
            next_position = position

        # Prevent movement into obstacles.
        elif next_position in DEFAULT_OBSTACLES:
            next_position = position

        position = next_position

        # Mark newly visited cell.
        cell_id = CELL_IDS[position]
        visited_mask |= (1 << cell_id)

        path.append(position)

        visited_count = visited_mask.bit_count()

        if (
            position == goal
            and visited_count == TOTAL_CELLS
        ):
            done = True
            break

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "success": done,
        "path": path,
        "steps": len(path) - 1,
        "visited_cells": visited_mask.bit_count(),
        "total_cells": TOTAL_CELLS,
        "execution_time": round(execution_time, 4),
        "message": (
            "DQN completed full grid coverage!"
            if done
            else "DQN could not complete grid coverage."
        )
    }


# ==========================================
# RESET NAVIGATION
# ==========================================

def reset_navigation():

    navigation["start"] = DEFAULT_START
    navigation["goal"] = DEFAULT_GOAL
    navigation["obstacles"] = set(DEFAULT_OBSTACLES)

    navigation["path"] = []
    navigation["path_index"] = 0
    navigation["visited_nodes"] = 0
    navigation["execution_time"] = 0
    navigation["running"] = False
    navigation["algorithm"] = "astar"
    navigation["visited_cells"] = 0


# ==========================================
# GET CURRENT GRID
# ==========================================

@app.route("/api/status", methods=["GET"])
def get_status():

    return jsonify({
        "success": True,
        "rows": ROWS,
        "cols": COLS,
        "start": list(navigation["start"]),
        "goal": list(navigation["goal"]),
        "obstacles": [
            list(cell)
            for cell in sorted(navigation["obstacles"])
        ],
        "path": [
            list(cell)
            for cell in navigation["path"]
        ],
        "path_index": navigation["path_index"],
        "visited_nodes": navigation["visited_nodes"],
        "visited_cells": navigation["visited_cells"],
        "execution_time": navigation["execution_time"],
        "running": navigation["running"],
        "algorithm": navigation["algorithm"]
    })


# ==========================================
# PLAN ROUTE - ASTAR OR DQN
# ==========================================

@app.route("/api/plan", methods=["POST"])
def plan_route():

    data = request.get_json(silent=True) or {}

    algorithm = str(
        data.get("algorithm", "astar")
    ).lower()

    # --------------------------------------
    # DQN MODE
    # --------------------------------------

    if algorithm == "dqn":

        # DQN only supports the maze it was trained on.
        start_input = data.get(
            "start", list(DEFAULT_START)
        )

        goal_input = data.get(
            "goal", list(DEFAULT_GOAL)
        )

        obstacles_input = data.get(
            "obstacles",
            [list(cell) for cell in DEFAULT_OBSTACLES]
        )

        try:
            requested_obstacles = {
                tuple(cell) for cell in obstacles_input
            }
        except (TypeError, ValueError):
            return jsonify({
                "success": False,
                "message": "Invalid obstacle configuration."
            }), 400

        if (
            not valid_cell(start_input)
            or not valid_cell(goal_input)
            or tuple(start_input) != DEFAULT_START
            or tuple(goal_input) != DEFAULT_GOAL
            or requested_obstacles != DEFAULT_OBSTACLES
        ):
            return jsonify({
                "success": False,
                "message": (
                    "DQN currently supports only its trained "
                    "default maze. Use A* for editable mazes."
                )
            }), 400

        result = dqn_plan()

        if not result["success"]:
            return jsonify(result), 400

        navigation["start"] = DEFAULT_START
        navigation["goal"] = DEFAULT_GOAL
        navigation["obstacles"] = set(DEFAULT_OBSTACLES)

        navigation["path"] = result["path"]
        navigation["path_index"] = 0
        navigation["visited_nodes"] = result["steps"]
        navigation["visited_cells"] = result["visited_cells"]
        navigation["execution_time"] = result["execution_time"]
        navigation["running"] = True
        navigation["algorithm"] = "dqn"

        return jsonify({
            "success": True,
            "message": result["message"],
            "algorithm": "dqn",
            "path": [
                list(cell) for cell in result["path"]
            ],
            "distance": result["steps"],
            "steps": result["steps"],
            "visited_cells": result["visited_cells"],
            "total_cells": result["total_cells"],
            "execution_time": result["execution_time"],
            "start": list(DEFAULT_START),
            "goal": list(DEFAULT_GOAL)
        })

    # --------------------------------------
    # ASTAR MODE
    # --------------------------------------

    if algorithm != "astar":
        return jsonify({
            "success": False,
            "message": "Choose either 'astar' or 'dqn'."
        }), 400

    obstacles_input = data.get(
        "obstacles",
        [list(cell) for cell in DEFAULT_OBSTACLES]
    )

    start_input = data.get(
        "start", list(DEFAULT_START)
    )

    goal_input = data.get(
        "goal", list(DEFAULT_GOAL)
    )

    if not isinstance(obstacles_input, list):
        return jsonify({
            "success": False,
            "message": "Obstacles must be a list."
        }), 400

    if (
        not valid_cell(start_input)
        or not valid_cell(goal_input)
    ):
        return jsonify({
            "success": False,
            "message": "Invalid start or goal position."
        }), 400

    obstacles = set()

    for cell in obstacles_input:

        if not valid_cell(cell):
            return jsonify({
                "success": False,
                "message": f"Invalid obstacle position: {cell}"
            }), 400

        obstacles.add(tuple(cell))

    start = tuple(start_input)
    goal = tuple(goal_input)

    if start == goal:
        return jsonify({
            "success": False,
            "message": "Start and goal must be different."
        }), 400

    if start in obstacles or goal in obstacles:
        return jsonify({
            "success": False,
            "message": "Start or goal cannot be an obstacle."
        }), 400

    result = astar(start, goal, obstacles)

    navigation["start"] = start
    navigation["goal"] = goal
    navigation["obstacles"] = obstacles

    navigation["path"] = result["path"]
    navigation["path_index"] = 0
    navigation["visited_nodes"] = result["visited_nodes"]
    navigation["visited_cells"] = 0
    navigation["execution_time"] = result["execution_time"]
    navigation["running"] = bool(result["path"])
    navigation["algorithm"] = "astar"

    if not result["path"]:

        return jsonify({
            "success": False,
            "message": "No valid path exists. Change the obstacles.",
            "path": [],
            "visited_nodes": result["visited_nodes"],
            "execution_time": result["execution_time"]
        })

    return jsonify({
        "success": True,
        "message": "A* shortest path found!",
        "algorithm": "astar",
        "path": [
            list(cell)
            for cell in result["path"]
        ],
        "distance": len(result["path"]) - 1,
        "visited_nodes": result["visited_nodes"],
        "execution_time": result["execution_time"],
        "start": list(start),
        "goal": list(goal)
    })


# ==========================================
# MOVE ROBOT ONE STEP
# ==========================================

@app.route("/api/step", methods=["POST"])
def move_robot():

    if not navigation["path"]:

        return jsonify({
            "success": False,
            "message": "Calculate a path first."
        }), 400

    if navigation["path_index"] >= len(navigation["path"]) - 1:

        navigation["running"] = False

        return jsonify({
            "success": True,
            "done": True,
            "position": list(navigation["path"][-1]),
            "message": "Navigation completed!"
        })

    navigation["path_index"] += 1

    position = navigation["path"][
        navigation["path_index"]
    ]

    done = (
        navigation["path_index"]
        == len(navigation["path"]) - 1
    )

    if done:
        navigation["running"] = False

    return jsonify({
        "success": True,
        "done": done,
        "position": list(position),
        "step": navigation["path_index"],
        "distance": len(navigation["path"]) - 1,
        "algorithm": navigation["algorithm"]
    })


# ==========================================
# RESET API
# ==========================================

@app.route("/api/reset", methods=["POST"])
def reset_api():

    reset_navigation()

    return jsonify({
        "success": True,
        "message": "Grid reset successfully."
    })


# ==========================================
# HOME
# ==========================================

@app.route("/")
def home():

    return """
    <h1>SmartPath AI Backend</h1>
    <p>A* Search and Deep Q-Learning APIs are running.</p>
    <p>Test the API at /api/status</p>
    """


# ==========================================
# RUN SERVER
# ==========================================

if __name__ == "__main__":

    print("=" * 45)
    print("SMARTPATH AI - A* + DEEP Q-LEARNING")
    print("=" * 45)

    if dqn_agent is not None:
        print("DQN model: READY")
    else:
        print("DQN model: NOT AVAILABLE")
        print(dqn_model_error)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )
