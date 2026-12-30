
const API = "http://127.0.0.1:5000/api";

let rows = 5;
let cols = 5;

let start = [0, 0];
let goal = [4, 4];

let obstacles = [];
let path = [];
let currentPosition = [0, 0];

let isRunning = false;
let isPaused = false;
let timer = null;

let robotSpeed = 500;

const speedSlider = document.getElementById("speedSlider");
const speedValue = document.getElementById("speedValue");

speedSlider.addEventListener("input", () => {
    const speeds = {
        1: { delay: 1000, label: "Slow" },
        2: { delay: 500, label: "Normal" },
        3: { delay: 150, label: "Fast" }
    };

    const selected = speeds[speedSlider.value];

    robotSpeed = selected.delay;
    speedValue.textContent = selected.label;
});


const grid = document.getElementById("grid");

const findBtn = document.getElementById("findBtn");
const runBtn = document.getElementById("runBtn");
const pauseBtn = document.getElementById("pauseBtn");
const resetBtn = document.getElementById("resetBtn");

const distanceEl = document.getElementById("distance");
const visitedEl = document.getElementById("visitedNodes");
const timeEl = document.getElementById("executionTime");
const positionEl = document.getElementById("position");
const statusEl = document.getElementById("navigationStatus");
const messageEl = document.getElementById("statusMessage");

function sameCell(a, b) {
    return a[0] === b[0] && a[1] === b[1];
}

function isObstacle(cell) {
    return obstacles.some(o => sameCell(o, cell));
}

// LOAD INITIAL GRID
async function initializeGrid() {
    try {
        const response = await fetch(`${API}/status`);

        if (!response.ok) {
            throw new Error("Backend connection failed");
        }

        const data = await response.json();

        rows = data.rows;
        cols = data.cols;
        start = data.start;
        goal = data.goal;
        obstacles = data.obstacles;

        currentPosition = [...start];

        renderGrid();

        messageEl.textContent =
            "Click empty cells to add or remove obstacles.";

    } catch (error) {
        messageEl.textContent =
            "Cannot connect to backend. Start Flask first.";

        console.error(error);
    }
}

// DISPLAY GRID
function renderGrid() {

    grid.innerHTML = "";

    grid.style.gridTemplateColumns =
        `repeat(${cols}, 65px)`;

    for (let r = 0; r < rows; r++) {

        for (let c = 0; c < cols; c++) {

            const cell = [r, c];

            const button = document.createElement("button");

            button.classList.add("cell");

            let symbol = "";

            if (sameCell(cell, currentPosition)) {
                symbol = "🤖";
                button.classList.add("current");

            } else if (sameCell(cell, start)) {
                symbol = "S";
                button.classList.add("start");

            } else if (sameCell(cell, goal)) {
                symbol = "G";
                button.classList.add("goal");

            } else if (isObstacle(cell)) {
                symbol = "×";
                button.classList.add("obstacle");

            } else if (path.some(p => sameCell(p, cell))) {
                symbol = "•";
                button.classList.add("path");
            }

            button.textContent = symbol;

            button.title = `Row ${r}, Column ${c}`;

            button.addEventListener("click", () => {
                toggleObstacle(cell);
            });

            grid.appendChild(button);
        }
    }
}

// ADD OR REMOVE OBSTACLES
function toggleObstacle(cell) {

    if (sameCell(cell, start) || sameCell(cell, goal)) {
        messageEl.textContent =
            "Start and Goal positions cannot become obstacles.";
        return;
    }

    if (isRunning) {
        messageEl.textContent =
            "Pause or finish the robot before editing obstacles.";
        return;
    }

    if (isObstacle(cell)) {

        obstacles = obstacles.filter(
            o => !sameCell(o, cell)
        );

    } else {

        obstacles.push([...cell]);
    }

    // Old path is no longer valid
    path = [];

    currentPosition = [...start];

    resetMetrics();

    renderGrid();

    messageEl.textContent =
        "Obstacle layout changed. Find a new shortest path.";
}

// RESET ANALYTICS
function resetMetrics() {

    distanceEl.textContent = "0";
    visitedEl.textContent = "0";
    timeEl.textContent = "0 ms";

    positionEl.textContent =
        `(${start[0]}, ${start[1]})`;

    statusEl.textContent = "Idle";
}

// FIND SHORTEST PATH
async function findShortestPath() {

    if (isRunning) {
        return;
    }

    try {

        statusEl.textContent = "Calculating...";

        messageEl.textContent =
            "A* is searching for the shortest route...";

        const response = await fetch(`${API}/plan`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                start: start,
                goal: goal,
                obstacles: obstacles
            })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {

            path = [];

            renderGrid();

            distanceEl.textContent = "0";
            visitedEl.textContent =
                data.visited_nodes ?? 0;

            timeEl.textContent =
                `${data.execution_time ?? 0} ms`;

            statusEl.textContent = "No Path";

            messageEl.textContent =
                data.message || "No valid route found!";

            return;
        }

        path = data.path;

        currentPosition = [...start];

        distanceEl.textContent = data.distance;

        visitedEl.textContent = data.visited_nodes;

        timeEl.textContent =
            `${data.execution_time} ms`;

        positionEl.textContent =
            `(${start[0]}, ${start[1]})`;

        statusEl.textContent = "Path Found";

        messageEl.textContent =
            "Shortest path found! Ready to move.";

        renderGrid();

    } catch (error) {

        console.error(error);

        statusEl.textContent = "Error";

        messageEl.textContent =
            "Unable to calculate path. Check Flask server.";
    }
}

// MOVE ROBOT ONE STEP
async function moveRobot() {

    if (!isRunning || isPaused) {
        return;
    }

    try {

        const response = await fetch(`${API}/step`, {
            method: "POST"
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || "Robot movement failed");
        }

        currentPosition = data.position;

        positionEl.textContent =
            `(${currentPosition[0]}, ${currentPosition[1]})`;

        renderGrid();

        if (data.done) {

            isRunning = false;
            isPaused = false;

            statusEl.textContent = "Completed";

            messageEl.textContent =
                "Robot successfully reached the goal!";

            pauseBtn.textContent = "Pause";

            return;
        }

        timer = setTimeout(moveRobot, robotSpeed);

    } catch (error) {

        console.error(error);

        isRunning = false;

        statusEl.textContent = "Error";

        messageEl.textContent =
            "Robot movement failed. Check backend.";
    }
}

// START OR RESUME ROBOT
async function runRobot() {

    if (isRunning) {

        if (isPaused) {

            isPaused = false;

            pauseBtn.textContent = "Pause";

            statusEl.textContent = "Running";

            moveRobot();
        }

        return;
    }

    if (path.length === 0) {

        messageEl.textContent =
            "Find a shortest path first.";

        return;
    }

    if (sameCell(currentPosition, goal)) {
        messageEl.textContent =
            "Robot has already reached the goal. Find a new path.";
        return;
    }

    isRunning = true;
    isPaused = false;

    pauseBtn.textContent = "Pause";

    statusEl.textContent = "Running";

    messageEl.textContent = "Robot is moving...";

    moveRobot();
}

// PAUSE OR RESUME
function pauseRobot() {

    if (!isRunning) {
        return;
    }

    if (!isPaused) {

        isPaused = true;

        clearTimeout(timer);

        pauseBtn.textContent = "Resume";

        statusEl.textContent = "Paused";

        messageEl.textContent =
            "Robot paused.";

    } else {

        runRobot();
    }
}

// RESET GRID
async function resetGrid() {

    clearTimeout(timer);

    isRunning = false;
    isPaused = false;

    try {

        const response = await fetch(`${API}/reset`, {
            method: "POST"
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.message || "Reset failed");
        }

        rows = data.rows;
        cols = data.cols;

        start = data.start;
        goal = data.goal;

        obstacles = data.obstacles;

        path = [];

        currentPosition = [...start];

        resetMetrics();

        pauseBtn.textContent = "Pause";

        statusEl.textContent = "Idle";

        messageEl.textContent =
            "Grid reset successfully.";

        renderGrid();

    } catch (error) {

        console.error(error);

        messageEl.textContent =
            "Could not reset grid. Check backend.";
    }
}

// BUTTON EVENTS
findBtn.addEventListener("click", findShortestPath);

runBtn.addEventListener("click", runRobot);

pauseBtn.addEventListener("click", pauseRobot);

resetBtn.addEventListener("click", resetGrid);

// INITIALIZE
initializeGrid();


// CLEAR ALL OBSTACLES
function clearObstacles() {

    if (isRunning) {
        messageEl.textContent = "Pause the robot before editing!";
        return;
    }

    obstacles = [];
    path = [];
    currentPosition = [...start];

    resetMetrics();
    renderGrid();

    messageEl.textContent =
        "All obstacles cleared! Build your own maze.";
}

// GENERATE RANDOM MAZE
function generateRandomMaze() {

    if (isRunning) {
        messageEl.textContent = "Pause the robot before editing!";
        return;
    }

    obstacles = [];
    path = [];
    currentPosition = [...start];

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {

            const cell = [r, c];

            if (
                !sameCell(cell, start) &&
                !sameCell(cell, goal) &&
                Math.random() < 0.25
            ) {
                obstacles.push(cell);
            }
        }
    }

    resetMetrics();
    renderGrid();

    messageEl.textContent =
        "New maze created! Find a path for your robot.";
}

// CONNECT NEW BUTTONS
document.getElementById("clearBtn")
    .addEventListener("click", clearObstacles);

document.getElementById("randomBtn")
    .addEventListener("click", generateRandomMaze);
