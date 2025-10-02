import numpy as np

# Patch untuk kompatibilitas numpy >= 1.24
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

import gym
import tensorflow as tf
from tensorflow import keras
from collections import deque
import random
import matplotlib.pyplot as plt

# Inisialisasi environment OpenAI Gym
env = gym.make("CartPole-v1")

# Parameter DRL
state_size = env.observation_space.shape[0]
action_size = env.action_space.n
learning_rate = 0.001
gamma = 0.95

epsilon = 1.0
epsilon_min = 0.01
epsilon_decay = 0.995
batch_size = 32
memory = deque(maxlen=2000)

# Bangun model utama (online network)
def build_model():
    model = keras.Sequential([
        keras.layers.Dense(24, input_shape=(state_size,), activation="relu"),
        keras.layers.Dense(24, activation="relu"),
        keras.layers.Dense(action_size, activation="linear")
    ])
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=learning_rate))
    return model

model = build_model()

# Bangun target network (salinan dari online model)
target_model = build_model()
target_model.set_weights(model.get_weights())

# Fungsi pilih aksi (epsilon-greedy)
def select_action(state, epsilon):
    if np.random.rand() <= epsilon:
        return np.random.choice(action_size)  # Eksplorasi
    q_values = model.predict(state, verbose=0)
    return np.argmax(q_values[0])  # Eksploitasi

# Training loop
episodes = 1000
all_scores = []

for episode in range(episodes):
    state = env.reset()
    if isinstance(state, tuple):  # gym versi baru
        state = state[0]
    state = np.reshape(state, [1, state_size])
    total_score = 0

    for time in range(500):
        action = select_action(state, epsilon)
        result = env.step(action)
        if len(result) == 5:
            next_state, reward, terminated, truncated, _ = result
            done = terminated or truncated
        else:
            next_state, reward, done, _ = result

        next_state = np.reshape(next_state, [1, state_size])
        memory.append((state, action, reward, next_state, done))
        state = next_state
        total_score += reward

        if done:
            break

    # Replay (update online model)
    if len(memory) > batch_size:
        minibatch = random.sample(memory, batch_size)
        for s, a, r, s_next, d in minibatch:
            target = r
            if not d:
                target += gamma * np.amax(target_model.predict(s_next, verbose=0)[0])
            target_f = model.predict(s, verbose=0)
            target_f[0][a] = target
            model.fit(s, target_f, epochs=1, verbose=0)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay

    all_scores.append(total_score)
    print(f"Episode {episode+1}/{episodes}, Score: {total_score}, Epsilon: {epsilon:.3f}")

    # Update target network tiap 10 episode
    if episode % 10 == 0:
        target_model.set_weights(model.get_weights())
        print("Target network diperbarui!")

print("Training selesai!")

# Simpan model
model.save("DQN_CartPole_Week5_1000.keras")
print("Model tersimpan sebagai DQN_CartPole_Week5_1000.keras")

# Simpan grafik score ke JPG
plt.figure()
plt.plot(all_scores, label="Score per Episode")
plt.axhline(y=195, color='r', linestyle='--', label="Solved Threshold (195)")
plt.xlabel("Episode")
plt.ylabel("Score")
plt.title("Training CartPole dengan DQN + Target Network (1000 Episode)")
plt.legend()
plt.savefig("Grafik_DQN_CartPole_Training 1000.jpg")
plt.close()
print("Grafik training tersimpan sebagai Grafik_DQN_CartPole_Training 1000.jpg")
