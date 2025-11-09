import gym
import d4rl
import torch

env = gym.make("ant-random-v2")
dataset = env.get_dataset()
print("Obs shape:", dataset["observations"].shape)
print("Acts shape:", dataset["actions"].shape)
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")
