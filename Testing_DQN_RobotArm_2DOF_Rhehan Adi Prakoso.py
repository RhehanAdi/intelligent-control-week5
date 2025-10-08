import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import time

# ===== ENVIRONMENT (SAMA SEPERTI TRAINING) =====
class TwoLinkArmEnv:
    def __init__(self):
        self.link_length = [1.0, 1.0]
        self.joint_angles = np.zeros(2)
        self.target = np.array([1.5, 1.5])
        self.action_space = 9
        self.observation_space = 4
        self.max_step = 200
        self.step_count = 0
        self.fig, self.ax = None, None

    def reset(self):
        self.joint_angles = np.random.uniform(-np.pi/2, np.pi/2, 2)
        self.step_count = 0
        return self._get_state()

    def _get_state(self):
        x = self.link_length[0]*np.cos(self.joint_angles[0]) + \
            self.link_length[1]*np.cos(np.sum(self.joint_angles))
        y = self.link_length[0]*np.sin(self.joint_angles[0]) + \
            self.link_length[1]*np.sin(np.sum(self.joint_angles))
        diff = self.target - np.array([x, y])
        return np.concatenate((self.joint_angles, diff))

    def step(self, action):
        move = [-0.05, 0.0, 0.05]
        a1 = move[action // 3]
        a2 = move[action % 3]
        self.joint_angles += np.array([a1, a2])
        self.joint_angles = np.clip(self.joint_angles, -np.pi, np.pi)
        self.step_count += 1

        next_state = self._get_state()
        x = self.link_length[0]*np.cos(self.joint_angles[0]) + \
            self.link_length[1]*np.cos(np.sum(self.joint_angles))
        y = self.link_length[0]*np.sin(self.joint_angles[0]) + \
            self.link_length[1]*np.sin(np.sum(self.joint_angles))
        dist = np.linalg.norm(self.target - np.array([x, y]))

        reward = max(0, 1.0 - dist)
        if dist < 0.05:
            reward += 1.0

        done = dist < 0.05 or self.step_count >= self.max_step
        return next_state, reward, done, {}

    def render(self):
        # Gambar gerakan lengan robot
        x1 = self.link_length[0]*np.cos(self.joint_angles[0])
        y1 = self.link_length[0]*np.sin(self.joint_angles[0])
        x2 = x1 + self.link_length[1]*np.cos(np.sum(self.joint_angles))
        y2 = y1 + self.link_length[1]*np.sin(np.sum(self.joint_angles))

        if self.fig is None:
            plt.ion()
            self.fig, self.ax = plt.subplots()
        self.ax.clear()
        self.ax.plot([0, x1, x2], [0, y1, y2], 'o-', lw=3)
        self.ax.plot(self.target[0], self.target[1], 'rx', ms=10)
        self.ax.set_xlim(-2, 2)
        self.ax.set_ylim(-2, 2)
        self.ax.set_aspect('equal')
        self.ax.set_title("Testing DQN Robot Arm 2-DOF")
        plt.draw()
        plt.pause(0.001)

    def close(self):
        if self.fig is not None:
            plt.ioff()
            plt.close(self.fig)

# ===== LOAD MODEL =====
model_path = "DQN_RobotArm_2DOF_Rhehan Adi.keras"
model = keras.models.load_model(model_path)
print(f"Model '{model_path}' berhasil dimuat!\n")

# ===== INISIALISASI ENVIRONMENT =====
env = TwoLinkArmEnv()
state_size = env.observation_space
action_size = env.action_space

# ===== TESTING LOOP =====
test_episodes = 100
test_rewards = []

for episode in range(test_episodes):
    state = env.reset()
    total_reward = 0

    for step in range(env.max_step):
        # Prediksi aksi terbaik dari model
        q_values = model.predict(state.reshape(1, -1), verbose=0)
        action = np.argmax(q_values[0])

        next_state, reward, done, _ = env.step(action)
        env.render()

        total_reward += reward
        state = next_state
        time.sleep(0.02)

        if done:
            print(f"Episode {episode+1} selesai, total reward: {total_reward:.2f}")
            break

    test_rewards.append(total_reward)

env.close()
print("\nTesting selesai!")

# ===== SIMPAN GRAFIK HASIL TESTING =====
plt.figure()
plt.plot(test_rewards, marker='o', color='b')
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Testing DQN Robot Arm 2-DOF")
plt.grid(True)
plt.savefig("Grafik_DQN_RobotArm_Testing.jpg")
plt.close()

print("Grafik hasil testing disimpan sebagai 'Grafik_DQN_RobotArm_Testing.jpg'")
