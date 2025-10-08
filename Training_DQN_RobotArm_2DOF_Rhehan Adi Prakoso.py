import numpy as np
import tensorflow as tf
from tensorflow import keras
import random
from collections import deque
import matplotlib.pyplot as plt

# ===== ENVIRONMENT =====
class TwoLinkArmEnv:
    def __init__(self):
        self.link_length = [1.0, 1.0]
        self.joint_angles = np.zeros(2)
        self.target = np.array([1.5, 1.5])
        self.action_space = 9
        self.observation_space = 4
        self.max_step = 200
        self.step_count = 0

    def reset(self):
        self.joint_angles = np.random.uniform(-np.pi/2, np.pi/2, 2)
        self.step_count = 0
        return self._get_state()

    def _get_state(self):
        x = self.link_length[0]*np.cos(self.joint_angles[0]) + self.link_length[1]*np.cos(np.sum(self.joint_angles))
        y = self.link_length[0]*np.sin(self.joint_angles[0]) + self.link_length[1]*np.sin(np.sum(self.joint_angles))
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
        x = self.link_length[0]*np.cos(self.joint_angles[0]) + self.link_length[1]*np.cos(np.sum(self.joint_angles))
        y = self.link_length[0]*np.sin(self.joint_angles[0]) + self.link_length[1]*np.sin(np.sum(self.joint_angles))
        dist = np.linalg.norm(self.target - np.array([x, y]))

        # ===== Reward positif =====
        reward = max(0, 1.0 - dist)  # semakin dekat target, reward mendekati 1
        if dist < 0.05:  # bonus saat sangat dekat
            reward += 1.0

        done = dist < 0.05 or self.step_count >= self.max_step
        return next_state, reward, done, {}

# ===== HYPERPARAMETER DQN =====
env = TwoLinkArmEnv()
state_size = env.observation_space
action_size = env.action_space
learning_rate = 0.001
gamma = 0.95
epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 64
memory = deque(maxlen=5000)
episodes = 1000

# ===== MODEL DQN =====
def build_model():
    model = keras.Sequential([
        keras.layers.Dense(64, input_shape=(state_size,), activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(action_size, activation='linear')
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), loss='mse')
    return model

model = build_model()
target_model = build_model()
target_model.set_weights(model.get_weights())

# ===== PILIH AKSI =====
def select_action(state, epsilon):
    if np.random.rand() <= epsilon:
        return np.random.randint(action_size)
    q_values = model.predict(state.reshape(1, -1), verbose=0)
    return np.argmax(q_values[0])

# ===== TRAINING LOOP =====
scores = []

for ep in range(1, episodes+1):
    state = env.reset()
    total_reward = 0

    for t in range(env.max_step):
        action = select_action(state, epsilon)
        next_state, reward, done, _ = env.step(action)
        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward

        # TRAIN BATCH
        if len(memory) >= batch_size:
            minibatch = random.sample(memory, batch_size)
            states_mb = np.array([m[0] for m in minibatch])
            actions_mb = np.array([m[1] for m in minibatch])
            rewards_mb = np.array([m[2] for m in minibatch])
            next_states_mb = np.array([m[3] for m in minibatch])
            dones_mb = np.array([m[4] for m in minibatch])

            target = model.predict(states_mb, verbose=0)
            target_next = target_model.predict(next_states_mb, verbose=0)
            for i in range(batch_size):
                target[i, actions_mb[i]] = rewards_mb[i] + (0 if dones_mb[i] else gamma * np.max(target_next[i]))
            model.fit(states_mb, target, epochs=1, verbose=0)

        if t % 20 == 0 or done:
            print(f"Episode {ep}, Step {t}, Total Reward: {total_reward:.2f}, Epsilon: {epsilon:.3f}")

        if done:
            break

    # Update epsilon
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    # Update target model tiap 10 episode
    if ep % 10 == 0:
        target_model.set_weights(model.get_weights())
        print(f"Updated target model at episode {ep}")

    scores.append(total_reward)
    print(f"Episode {ep} finished, Total Reward: {total_reward:.2f}, Epsilon: {epsilon:.3f}")

# ===== SIMPAN MODEL DAN GRAFIK =====
model.save("DQN_RobotArm_2DOF_Rhehan Adi.keras")
plt.plot(scores)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Training DQN Robot Arm 2-DOF")
plt.savefig("Grafik_DQN_RobotArm_Training.jpg")
plt.close()

print("Training selesai! Model dan grafik tersimpan.")
