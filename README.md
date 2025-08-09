# Using ML to Protect ML: Defending against Malicious Clients in Public, Large-Scale Privacy-Preserving Model Training Scenarios

## Abstract

In machine learning applications using sensitive, distributed big data, i.e., medical data, voting records, etc., it must be assured that model training data cannot be recovered or exposed publicly. Currently, this inhibits wide-scale analysis of sensitive data across research institutions and industry partners. Next-generation models must be trained collectively, introducing a new set of security risks to the confidentiality of sensitive data. These security risks, such as model inversion, reconstruction attacks, etc., allow adversaries to extract the sensitive data on which models have been trained. To address this issue, differentially private training architectures, such as SplitFed Learning, have been introduced; these architectures keep sensitive data on-site and secure while training the model using information from the public gradients and following a distributed machine learning computing pattern. Still, they do not prevent the intrusion of malicious clients who can send incorrect data to collective training servers to leak parts of the sensitive data on which the model is trained. This paper addresses this vulnerability, developing robust detection mechanisms against adversaries who insert less than 1/3 of malicious clients into training and attempt to reveal sensitive data. Specifically, we propose a novel reinforcement learning machine-learning-based solution that can consistently defend against fixed and variable-based distance attacks from malicious clients and actively train itself to recognize malicious clients in numerous public model training scenarios. We then perform tests on publicly available datasets using edge devices and demonstrate the resilience of our approach against state-of-the-art attacks.

## Overview

The project demonstrates a novel _distributed_ implementation of SplitFed, a public, collaborative machine learning algorithm. It also presents a novel demonstration of the malicious client attack on the SplitFed algorithm and the implementation of a novel defense, MACAWED, that defends against this vulnerability and enables collaboration in ML across numerous fields and industries.

## Code Structure:

```
using_ml_to_protect_ml_implementation
├── README.md
├── distributed_system
│   ├── acc_metrics_output.txt
│   ├── client.py
│   ├── config.json
│   ├── data_prep.py
│   ├── distributed_system.proto
│   ├── fed_server.py
│   ├── init_config.json
│   ├── main_server.py
│   ├── malicious_prefed_server.py
│   ├── plots_fed_server
│   │   ├── Test_Accuracy_plot.png
│   │   ├── Test_Loss_plot.png
│   │   ├── Train_Accuracy_plot.png
│   │   └── Train_Loss_plot.png
│   ├── run_all_clients.py
│   ├── run_codegen.py
│   ├── test.py
│   └── train_MACAWED.py
└── requirements.txt
```

`distributed_system` contains the code developed as part of my research. This code was built upon a reference [mock-up](https://github.com/chandra2thapa/SplitFed-When-Federated-Learning-Meets-Split-Learning/tree/main) of the SplitFed algorithm (this reference did not have distributed capabilites).

## Setup Instructions

This project needs a version of Python between 3.9 to 3.11.

> **_IMPORTANT NOTE:_** Training the model with 50 clients has only been tested on an Apple M3 Max GPU with 128 GB of shared memory. Most machines may only be able to handle around 10 clients, and the number can be greater or lesser depending on the specifications (amount of GPU memory available, GPU performance). This project has only been tested to work on Macs, with slight modification needed for running on Debian-based Linux distributions.

1. Copy the `init_config.json` to `config.json`

2. Please download the data from the following link: `https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/data`

3. and then place it in the data folder: `distributed_system/data`
   
4. Create a virtual env, activate it, & install python packages:

```
python3.11 -m venv venv3
source venv3/bin/activate
pip install -r requirements.txt
```

5. Create a directory in `distributed_system` called `prepared_data`, and then run `data_prep.py` in `distributed_system` to generate the prepared data

6. Generate python stubs for gRPC using

```
python -m grpc_tools.protoc --proto_path=. ./distributed_system.proto --python_out=. --grpc_python_out=.
```

## Run Instructions

> Note: all scripts should be run in the virtual environment `venv3` created in setup

1. Start by running the federated averaging server: `python fed_server.py`

2. Run the Malicious Prefederation Server for the Malicious Clients: `python malicious_prefed_server.py`

3. Run the main servers and clients, all at once using: `python run_all_clients.py`
    > Note: this will automatically open new terminal windows for each of the main servers and clients. To run it manually one-by-one follow sub-bullet below
    - Start each main servers (from 0 to 10) using `python main_server.py 0`, `python main_server.py 1`, ...
    - Start each client (from 0 to 10) using `python client.py 0`, `python client.py 1`, ...

4. Run MACAWED algorithm using `python train_MACAWED.py`
