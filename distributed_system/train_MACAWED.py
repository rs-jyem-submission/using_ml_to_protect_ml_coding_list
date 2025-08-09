from stable_baselines3 import PPO
import gym
from gym import spaces
import numpy as np
import subprocess
import json

accs = []
cnt = 0
def update_accs_cnt():
    global accs, cnt
    with open('acc_metrics_output.txt', 'r') as f:
        lines = f.readlines()
        for line in lines:
            if line.startswith('NUM_METRICS_ALL:'):
                cnt = int(line.split(':')[1].strip())
            elif line.startswith('MACAWED ACC METRICS:'):
                array_str = line.split(':')[1].strip()
                accs = eval(array_str)   

class SplitFedEnv(gym.Env):
    def __init__(self, num_clients):
        super(SplitFedEnv, self).__init__()
        self.num_clients = num_clients
        self.action_space = spaces.MultiBinary(num_clients)
        self.observation_space = spaces.Box(low=0, high=1, shape=(num_clients,), dtype=np.float32)
        self.state = np.ones(num_clients, dtype=np.float32)

    def reset(self):
        self.state = np.ones(self.num_clients, dtype=np.float32)
        return self.state

    def step(self, action):
        self.state = np.where(action == 1, self.state, 1 - self.state)
        isolated_clients = []
        for i in range(num_clients):
            if self.state[i]==0:
                isolated_clients.append(i)

        config_file = open("config.json", 'r')
        config_json = json.load(config_file)
        config_file.close()
        config_json["ISOLATED_CLIENTS"] = isolated_clients
        config_file = open("config.json", 'w')
        json.dump(config_json, config_file, indent=4)
        config_file.close()

        try:
            update_accs_cnt()
        except:
            print("not able to update this time")
        orig_len = len(accs)
        orig_acc = accs[len(accs)-1]

        # look over window of previous clients in this epoch before move to next step
        while(len(accs)<orig_len+num_clients/2-1):
            try:
                update_accs_cnt()
            except:
                print("not able to update this time")

        print("exited while")

        info = {"accuracy": 0}
        if(len(accs) > 10):
            reward = accs[len(accs)-1] - orig_acc
            info = {"accuracy": accs[len(accs)-1]}
        else:
            reward = 0
        done = False
        return self.state, reward, done, info

    def render(self, mode='human'):
        print(f"Current state: {self.state}")


result = subprocess.run(["pwd"])

config_file = open("config.json")
config_json = json.load(config_file)
num_clients = len(config_json["CLIENTS_AND_PORTS"])
env = SplitFedEnv(num_clients)

# Initialize the PPO agent
model = PPO("MlpPolicy", env, verbose=1)

# Train the agent
model.learn(total_timesteps=5000)

# Save the model
model.save("ppo_splitfed")
