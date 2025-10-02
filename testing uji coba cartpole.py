import numpy as np

# Patch untuk kompatibilitas numpy >= 1.24
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_

import gym
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

# Load model hasil training
model = keras.models.load_model("Uji_Coba_Cartpole_Training_100.keras")
print("Model berhasil dimuat!")

# Inisialisasi environment dengan render mode human (untuk tampilkan jendela)
env = gym.make("CartPole-v1", render_mode="human")
state_size = env.observation_space.shape[0]

# Testing loop
test_episodes = 10
test_rewards = []

for episode in range(test_episodes):
    state = env.reset()
    if isinstance(state, tuple):  # gym versi baru
        state = state[0]
    state = np.reshape(state, [1, state_size])
    total_reward = 0

    for time in range(500):
        # Prediksi aksi terbaik dari model
        q_values = model.predict(state, verbose=0)
        action = np.argmax(q_values[0])  # exploitation penuh

        # Jalankan aksi
        result = env.step(action)
        if len(result) == 5:  # gym >= 0.26
            next_state, reward, terminated, truncated, _ = result
            done = terminated or truncated
        else:  # gym lama
            next_state, reward, done, _ = result

        # Update state
        state = np.reshape(next_state, [1, state_size])
        total_reward += reward

        # Jika episode selesai
        if done:
            break

    test_rewards.append(total_reward)
    print(f"Testing Episode {episode+1}: Score = {total_reward}")

print("Testing selesai!")

# Tutup environment setelah selesai testing
env.close()

# Simpan grafik hasil testing ke JPG
plt.figure()
plt.plot(test_rewards, marker='o', label="Reward per Episode (Testing)")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title(f"Testing CartPole dengan DQN ({test_episodes} Episode)")
plt.legend()
plt.savefig("Testing_CartPole_Reward.jpg")
plt.close()
print("Grafik reward testing tersimpan sebagai Testing_CartPole_Reward.jpg")
