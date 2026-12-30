# 🤖 SmartPath AI – Intelligent Robot Navigation Using DQN

### CODTECH Machine Learning Internship – Task [Task Number]

## 📌 Project Information

| Field | Details |
|---|---|
| Intern Name | Basina Harathi |
| Intern ID | CIS153 |
| Internship Domain | Machine Learning |
| Project Name | SmartPath AI |
| Task Number | 28 |
| Internship Duration | 6 weeks |
| Project Level | Advanced |
| Status | Completed |

## 📖 Project Overview

SmartPath AI is an intelligent robot navigation system that uses Deep Q-Learning (DQN) to learn how to move through a grid, avoid obstacles, visit accessible cells and reach a destination.

It also provides a web interface to visualize navigation and compare DQN with the A* algorithm.

## 🎯 Project Objectives

- Implement robot navigation using DQN.
- Train an agent to cover accessible grid cells.
- Avoid obstacles and reach the destination.
- Compare DQN with A* pathfinding.
- Build an interactive navigation interface.

## 🛠️ Technologies Used

- **Language:** Python
- **ML Framework:** PyTorch
- **Libraries:** NumPy, Matplotlib
- **Backend:** Flask, Flask-CORS
- **Frontend:** HTML, CSS, JavaScript
- **Tools:** Google Colab, VS Code, GitHub

## ⚙️ Project Workflow

1. **Environment Creation:** Create a 5×5 grid with obstacles and a destination.
2. **State Representation:** Convert the robot's position and visited cells into numerical features.
3. **Reward Design:** Give rewards for new cells and penalties for invalid movements.
4. **Model Training:** Train the DQN agent to learn navigation.
5. **Testing:** Evaluate the trained model.
6. **Integration:** Connect the model with Flask and the web interface.
7. **Simulation:** Display the robot's navigation path.

## 🏗️ Project Architecture

```text
       USER
         |
         v
   WEB INTERFACE
         |
         v
    FLASK BACKEND
         |
         v
   NAVIGATION MODEL
      /       \
     v         v
    DQN       A*
      \       /
       v     v
    PATH GENERATION
         |
         v
  ROBOT SIMULATION
         |
         v
  NAVIGATION ANALYTICS
```

## 🚀 Features

- DQN-based intelligent navigation.
- A* and DQN algorithm selection.
- Obstacle avoidance.
- Complete grid coverage.
- Interactive robot simulation.
- Navigation performance analytics.

## 🧠 DQN Model Architecture

| Layer | Configuration |
|---|---|
| Input | 23 features |
| Hidden Layer 1 | 128 neurons + ReLU |
| Hidden Layer 2 | 128 neurons + ReLU |
| Output | 4 movement actions |

**Available Actions:** Up, Down, Left and Right.

## 🎮 Reward Mechanism

| Agent Action | Reward |
|---|---:|
| Visit a new cell | +10 |
| Revisit a cell | -1 |
| Hit an obstacle | -5 |
| Move outside the grid | -5 |
| Complete coverage and reach goal | +100 |

## 📊 Model Testing Results

Tested on 100 episodes using the fixed trained environment.

| Metric | Result |
|---|---:|
| Test Episodes | 100 |
| Successful Episodes | 100 |
| Success Rate | 100% |
| Average Reward | 296 |
| Average Steps | 24 |
| Cells Covered | 21/21 |

*Note: Results apply to the original trained maze.*

## ▶️ How to Run the Project

**1. Clone the repository**

```bash
git clone https://github.com/ushaharathi6-glitch/Deep_Reniforcement_Q-learning
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Start the backend**

```bash
python backend/app.py
```

**4. Open the frontend**

Open `frontend/index.html` using VS Code Live Server.

**5. Run the simulation**

Select A* or DQN, click **Find My Path**, and then click **Let's Move!**.

## 🔌 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/status` | Get navigation status |
| POST | `/api/plan` | Generate a path |
| POST | `/api/step` | Move to the next step |
| POST | `/api/reset` | Reset the simulation |

## 📸 Screenshots

Add your actual project screenshots:

- Homepage
- Navigation Grid
- DQN Simulation
- Navigation Analytics

## 📚 Learning Outcomes

- Learned Deep Reinforcement Learning concepts.
- Implemented DQN using PyTorch.
- Worked with rewards and penalties.
- Understood Experience Replay and Target Networks.
- Developed Flask APIs.
- Integrated ML models with a web application.

## 🔮 Future Enhancements

- Train on different maze environments.
- Add real-time obstacle detection.
- Integrate with a physical ground robot.
- Explore advanced algorithms like Double DQN and PPO.

## 👩‍💻 Developed By

Basina Harathi


⭐ This project was developed as part of the CODTECH Machine Learning Internship.

**Learn • Build • Innovate 🚀**
