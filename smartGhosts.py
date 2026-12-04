# smartGhosts.py - نسخه اصلاح‌شده با MARL، هماهنگی مرکزی و رفع مشکلات
import cmd
from game import Agent, Directions, Actions
from pacman import GameState
import random
import util
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import os

# section of LOG
import logging
# Action 
LogAction = logging.getLogger(f"{__name__}.Action")

# Process
LogPross = logging.getLogger(f"{__name__}.Process")

# Set level section


LogAction.setLevel("DEBUG")
LogPross.setLevel("DEBUG")

LogAction.propagate = False
LogPross.propagate = False

# Handler section
CMDLogH = logging.StreamHandler()
CMDLogH.setLevel("INFO")

LogActionFileH = logging.FileHandler("ActionAI.log",mode="a",encoding="utf-8")
LogProssFileH = logging.FileHandler("ProcessAI.log",mode="a",encoding="utf-8")

# Formatter section
ActionFormater = logging.Formatter("{levelname}: {message}         {asctime}",style="{",datefmt="Date: %Y-%m-%d Time: %H:%M")

# Assemble section
LogActionFileH.setFormatter(ActionFormater)
LogAction.addHandler(LogActionFileH)

LogProssFileH.setFormatter(ActionFormater)
CMDLogH.setFormatter(ActionFormater)
LogPross.addHandler(CMDLogH)
LogPross.addHandler(LogProssFileH)


# بررسی نصب PyTorch
try:
    LogPross.debug(torch.__version__)
    #print(f"DEBUG: PyTorch version {torch.__version__}")
except ImportError:
    LogPross.critical("import torch error")
    raise ImportError("PyTorch is required for MARL. Install it using: pip install torch")

# سیستم هماهنگی مرکزی
class TeamCoordinator:
    def __init__(self):
        self.num_ghosts = 0
        self.roles = {}  # ghost_index -> role (0=Chaser, 1=Blocker, 2=Flanker)
        self.escape_paths = []
        self.team_state_history = deque(maxlen=20)
        
    def assign_roles(self, ghost_positions, pacman_pos, pacman_dir):
        """تخصیص پویا نقش‌ها بر اساس موقعیت‌ها"""
        self.num_ghosts = len(ghost_positions)
        angles = []
        
        for i, ghost_pos in enumerate(ghost_positions):
            dx = pacman_pos[0] - ghost_pos[0]
            dy = pacman_pos[1] - ghost_pos[1]
            angle = np.arctan2(dy, dx)
            angles.append(angle)
        
        sorted_indices = np.argsort(angles)
        self.roles = {}
        
        for i, ghost_idx in enumerate(sorted_indices):
            if i == 0:  # نزدیک‌ترین: Chaser
                self.roles[ghost_idx] = 0
            elif i == 1:  # دوم: Blocker
                self.roles[ghost_idx] = 1
            else:  # بقیه: Flanker
                self.roles[ghost_idx] = 2
        
        self.predict_escape_paths(pacman_pos, pacman_dir)
        
    def predict_escape_paths(self, pacman_pos, pacman_dir):
        """پیش‌بینی 4 مسیر فرار احتمالی"""
        directions = [Directions.NORTH, Directions.EAST, Directions.SOUTH, Directions.WEST]
        self.escape_paths = []
        
        for direction in directions:
            vector = Actions.directionToVector(direction)
            escape_pos = (pacman_pos[0] + vector[0]*2, pacman_pos[1] + vector[1]*2)
            self.escape_paths.append(escape_pos)
    
    def get_role_reward(self, ghost_index, ghost_pos, pacman_pos):
        """پاداش بر اساس نقش"""
        role = self.roles.get(ghost_index, 0)
        reward = 0
        
        if role == 0:  # Chaser
            dist = util.manhattanDistance(ghost_pos, pacman_pos)
            reward += max(0, 100 - dist * 10)
            
        elif role == 1:  # Blocker
            min_escape_dist = min([util.manhattanDistance(ghost_pos, path) for path in self.escape_paths])
            reward += max(0, 150 - min_escape_dist * 15)
            
        else:  # Flanker
            dx = pacman_pos[0] - ghost_pos[0]
            dy = pacman_pos[1] - ghost_pos[1]
            flank_angle = abs(np.arctan2(dy, dx) - np.pi/2)
            reward += 100 * (1 - flank_angle/np.pi)
            
        return reward

TEAM_COORDINATOR = TeamCoordinator()

# شبکه عصبی MARL
class MARLDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(MARLDQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)

class MARLGhost(Agent):
    def __init__(self, index):
        self.index = index
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        LogPross.debug(f"MARL Ghost {index} initialized on {self.device}")
        #print(f"DEBUG: MARL Ghost {index} initialized on {self.device}")

        # MARL DQN
        self.state_size = 15  # 9 فردی + 6 MARL
        self.action_size = 5
        self.action_map = [Directions.NORTH, Directions.EAST, Directions.SOUTH, Directions.WEST, Directions.STOP]
        self.action_to_idx = {act: idx for idx, act in enumerate(self.action_map)}
        
        self.q_network = MARLDQN(self.state_size, self.action_size).to(self.device)
        self.target_network = MARLDQN(self.state_size, self.action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=0.001)  # افزایش lr
        
        self.memory = deque(maxlen=15000)
        self.batch_size = 64
        self.gamma = 0.95
        self.epsilon = 0.9  # افزایش exploration
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995  # کندتر decay
        self.update_target_every = 100  # کاهش برای به‌روزرسانی سریع‌تر
        self.steps = 0

        self.pacman_pos_history = deque(maxlen=15)
        self.pacman_dir_history = deque(maxlen=15)
        self.pacman_velocity = 0.0
        self.role_history = deque(maxlen=10)
        self.last_role_reward = 0
        self.prev_dist = None  # برای پاداش کاهش فاصله

        self.last_state = None
        self.last_action_idx = None
        self.gameState = None

        self.load_model()

    def getFeatures(self, gameState: GameState):
        my_pos = gameState.getGhostPosition(self.index)
        pacman_pos = gameState.getPacmanPosition()
        pacman_state = gameState.getPacmanState()
        all_ghost_positions = gameState.getGhostPositions()
        other_ghosts = [pos for i, pos in enumerate(all_ghost_positions) if i+1 != self.index]
        
        foods = gameState.getFood().asList()
        capsules = gameState.getCapsules()

        # 9 ویژگی فردی
        dist_to_pacman = min(util.manhattanDistance(my_pos, pacman_pos), 15) / 15.0
        pacman_dir = pacman_state.getDirection()
        dir_code = {Directions.NORTH: 0, Directions.EAST: 1, Directions.SOUTH: 2, Directions.WEST: 3, Directions.STOP: 4}.get(pacman_dir, 4) / 4.0
        
        dir_change = 1.0 if len(self.pacman_dir_history) >= 2 and self.pacman_dir_history[-1] != self.pacman_dir_history[-2] else 0.0
        
        pattern_repeat = 0.0
        if len(self.pacman_pos_history) >= 4:
            recent_pos = list(self.pacman_pos_history)[-4:]
            if len(recent_pos) >= 4 and recent_pos[0] == recent_pos[2] and recent_pos[1] == recent_pos[3]:
                pattern_repeat = 1.0
        
        predicted_pos = (pacman_pos[0] + Actions.directionToVector(pacman_dir)[0], pacman_pos[1] + Actions.directionToVector(pacman_dir)[1])
        dist_to_predicted = min(util.manhattanDistance(my_pos, predicted_pos), 15) / 15.0
        close_to_pacman = 1.0 if dist_to_pacman < 5 else 0.0
        is_scared = 1.0 if gameState.getGhostState(self.index).scaredTimer > 0 else 0.0
        food_dist = min([util.manhattanDistance(pacman_pos, f) for f in foods + capsules], default=15) / 15.0
        velocity = min(self.pacman_velocity, 2.0) / 2.0

        # به‌روزرسانی تاریخچه
        self.pacman_pos_history.append(pacman_pos)
        self.pacman_dir_history.append(pacman_dir)
        if len(self.pacman_pos_history) >= 2:
            self.pacman_velocity = util.manhattanDistance(self.pacman_pos_history[-2], pacman_pos)

        # 6 ویژگی MARL
        TEAM_COORDINATOR.assign_roles(all_ghost_positions, pacman_pos, pacman_dir)
        current_role = TEAM_COORDINATOR.roles.get(self.index-1, 0)
        role_feature = current_role / 2.0
        self.role_history.append(current_role)
        
        role_reward_norm = min(TEAM_COORDINATOR.get_role_reward(self.index-1, my_pos, pacman_pos), 200) / 200.0
        team_coverage = len(set([TEAM_COORDINATOR.roles.get(i, 0) for i in range(TEAM_COORDINATOR.num_ghosts)])) / 3.0
        escape_blocked = sum(1 for path in TEAM_COORDINATOR.escape_paths 
                           if any(util.manhattanDistance(path, g) < 3 for g in all_ghost_positions)) / 4.0
        
        num_teammates = len(other_ghosts) / 4.0
        avg_teammate_dist = np.mean([util.manhattanDistance(my_pos, g) for g in other_ghosts]) / 20.0 if other_ghosts else 0.0

        # تأیید 15 ویژگی
        state = np.array([
            dist_to_pacman, dir_code, dir_change, pattern_repeat, dist_to_predicted,
            close_to_pacman, is_scared, food_dist, velocity,
            role_feature, role_reward_norm, team_coverage, escape_blocked,
            num_teammates, avg_teammate_dist
        ], dtype=np.float32)
        
        if len(state) != 15:
            LogPross.error(f"Expected 15 features, got {len(state)}")
            #print(f"ERROR: Expected 15 features, got {len(state)}")
            LogPross.critical(f"Feature vector mismatch: {len(state)} != 15")
            raise ValueError(f"Feature vector mismatch: {len(state)} != 15")
        
        return state

    def getLegalActions(self):
        from pacman import GhostRules  # اضافه‌شده
        if self.gameState is None:
            return [self.action_to_idx[Directions.STOP]]
        legal = GhostRules.getLegalActions(self.gameState, self.index)
        return [self.action_to_idx.get(a, self.action_to_idx[Directions.STOP]) for a in legal]

    def act(self, state, legal_actions):
        if not legal_actions:
            return self.action_to_idx[Directions.STOP]
        if random.random() <= self.epsilon:
            return random.choice(legal_actions)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        legal_q_values = [q_values[0][i].item() for i in legal_actions]
        return legal_actions[np.argmax(legal_q_values)]

    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.BoolTensor([e[4] for e in batch]).to(self.device)

        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_states).max(1)[0]
        target_q = rewards + (self.gamma * next_q * ~dones)

        loss = F.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

    def load_model(self):
        model_path = f"marl_ghost_{self.index}_dqn.pth"
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if checkpoint['q_network']['fc1.weight'].shape[1] != self.state_size:
                    LogPross.warning(f"Old model has {checkpoint['q_network']['fc1.weight'].shape[1]} features, expected {self.state_size}. Starting fresh!")
                    #print(f"WARNING: Old model has {checkpoint['q_network']['fc1.weight'].shape[1]} features, expected {self.state_size}. Starting fresh!")
                    return
                self.q_network.load_state_dict(checkpoint['q_network'])
                self.target_network.load_state_dict(checkpoint['target_network'])
                self.optimizer.load_state_dict(checkpoint['optimizer'])
                self.epsilon = checkpoint.get('epsilon', self.epsilon)
                LogPross.debug(f"Loaded MARL model for ghost {self.index} from {model_path}")
                #print(f"DEBUG: Loaded MARL model for ghost {self.index} from {model_path}")
            except Exception as e:
                LogPross.debug(f"Failed to load model: {e}. Starting fresh!")
                #print(f"DEBUG: Failed to load model: {e}. Starting fresh!")
        else:
            LogPross.debug(f"No model found for ghost {self.index}. Starting fresh!")
            #print(f"DEBUG: No model found for ghost {self.index}. Starting fresh!")

    def save_model(self):
        model_path = f"marl_ghost_{self.index}_dqn.pth"
        checkpoint = {
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }
        torch.save(checkpoint, model_path)
        LogPross.debug(f"Saved MARL model for ghost {self.index} to {model_path}")
        #print(f"DEBUG: Saved MARL model for ghost {self.index} to {model_path}")

    def getAction(self, gameState: GameState):
        self.gameState = gameState
        state = self.getFeatures(gameState)
        legal_actions = self.getLegalActions()

        # پاداش‌ها
        reward = 0
        pacman_pos = gameState.getPacmanPosition()
        my_pos = gameState.getGhostPosition(self.index)
        dist_to_pacman = util.manhattanDistance(my_pos, pacman_pos)

        # پاداش‌های فردی
        if dist_to_pacman < 2: reward += 400
        elif dist_to_pacman < 5: reward += 150
        if gameState.getGhostState(self.index).scaredTimer > 0: reward -= 200

        # پاداش کاهش فاصله
        if self.prev_dist is not None:
            reward += max(0, (self.prev_dist - dist_to_pacman) * 50)
        self.prev_dist = dist_to_pacman

        # پاداش سرعت
        if self.pacman_velocity > 0.5: reward += 75 * self.pacman_velocity
        elif self.pacman_velocity == 0: reward += 50

        # پاداش MARL
        role_reward = TEAM_COORDINATOR.get_role_reward(self.index-1, my_pos, pacman_pos)
        reward += role_reward
        
        ghosts_near = sum(1 for g in gameState.getGhostPositions() if util.manhattanDistance(g, pacman_pos) < 4)
        if ghosts_near >= 3: reward += 800

        if gameState.isWin(): reward -= 2500
        if gameState.isLose(): reward += 1500

        # انتخاب اکشن (greedy در 1000 استپ اول)
        if self.steps < 1000:  # شروع با greedy chase
            dx = pacman_pos[0] - my_pos[0]
            dy = pacman_pos[1] - my_pos[1]
            best_dir = Directions.SOUTH if dy > 0 else Directions.NORTH if dy < 0 else Directions.EAST if dx > 0 else Directions.WEST
            action_idx = self.action_to_idx.get(best_dir, self.action_to_idx[Directions.STOP])
            if action_idx not in legal_actions:
                action_idx = random.choice(legal_actions)
        else:
            action_idx = self.act(state, legal_actions)

        # به‌روزرسانی
        if self.last_state is not None and self.last_action_idx is not None:
            done = gameState.isWin() or gameState.isLose()
            self.memory.append((self.last_state, self.last_action_idx, reward, state, done))
            self.replay()
            self.steps += 1
            if self.steps % self.update_target_every == 0:
                self.update_target_network()

        action = self.action_map[action_idx]
        self.last_state = state.copy()
        self.last_action_idx = action_idx
 
        # دیباگ
        LogAction.info(f"Ghost{self.index}: dist={dist_to_pacman:.2f}, action={action}, role={TEAM_COORDINATOR.roles.get(self.index-1, 0)}")
        #print(f"Ghost{self.index}: dist={dist_to_pacman:.2f}, action={action}, role={TEAM_COORDINATOR.roles.get(self.index-1, 0)}")
        
        return action

    def final(self, gameState):
        self.save_model()

def getSmartGhost(index):
    return MARLGhost(index)