import platform
import grpc
import distributed_system_pb2_grpc as pb2_grpc
import distributed_system_pb2 as pb2
import torch
import io
from google.protobuf.json_format import MessageToDict
import base64
import copy
import matplotlib.pyplot as plt
import matplotlib
import datetime
import time
import os
import numpy as np
import random
from pandas import DataFrame
from glob import glob
from PIL import Image
from sklearn.model_selection import train_test_split
import pandas as pd
import os.path
import math
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torch import nn
import torch
import matplotlib.pyplot as plt

from time import sleep
import json
import sys


#############################################################################################
# MODEL code
##############################################################################################


matplotlib.use('Agg')


SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.mps.manual_seed(SEED)
# NOTE: move to a central config file


frac = 1        # participation of clients; if 1 then 100% clients participate in SFLV2
lr = 0.0001

acc_train_collect_user = []
loss_train_collect_user = []

acc_test_collect_user = []
loss_test_collect_user = []

global_acc_train_list = []
global_loss_train_list = []

if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    print(torch.cuda.get_device_name(0))


# ===================================================================
program = "SFLV2 ResNet18 on HAM10000"
# this is to identify the program in the slurm outputs files
print(f"---------{program}----------")


# Using platform.system()
os_system = platform.system()


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if os_system == 'Linux':
    print("The operating system is Linux.")
elif os_system == 'Darwin':  # macOS returns 'Darwin'
    print("The operating system is macOS.")
    #device = torch.device('mps' if torch.mps.is_available() else 'cpu')
else:
    print(f"The operating system is {os_system}.")


print("Device Used:", device.type)

# To print in color -------test/train of the client side


def prRed(skk): print("\033[91m {}\033[00m" .format(skk))


def prGreen(skk): print("\033[92m {}\033[00m" .format(skk))


criterion = nn.CrossEntropyLoss()
count1 = 0
count2 = 0


# =====================================================================================================
#                           Client-side Model definition
# =====================================================================================================
# Model at client side


class ResNet18_client_side(nn.Module):
    def __init__(self):
        super(ResNet18_client_side, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        resudial1 = F.relu(self.layer1(x))
        out1 = self.layer2(resudial1)
        # adding the resudial inputs -- downsampling not required in this layer
        out1 = out1 + resudial1
        resudial2 = F.relu(out1)
        return resudial2

# ==============================================================================================================
#                                       Clients Side Program
# ==============================================================================================================


class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label




class Client(object):
    """Client-side functions associated with Training and Testing"""
    def __init__(self, net_client_model, CLIENT_ID, lr, device, dataset_train=None, dataset_test=None, idxs=None, idxs_test=None, epoch=None, epochs=None):
        self.CLIENT_ID = CLIENT_ID
        self.device = device
        self.lr = lr
        self.local_ep = 1
        # self.selected_clients = []
        self.ldr_train = DataLoader(DatasetSplit(
            dataset_train, idxs), batch_size=256, shuffle=True)
        self.ldr_test = DataLoader(DatasetSplit(
            dataset_test, idxs_test), batch_size=256, shuffle=True)
        self.epochs = epochs
        self.epoch = epoch
        self.batch_acc_train_list = []
        self.batch_loss_train_list = []
        self.batch_acc_test_list = []
        self.batch_loss_test_list = []

    def train_local(self, net):
        net.train()
        optimizer_client = torch.optim.Adam(net.parameters(), lr=self.lr)
        main_client_grpc = MainServerUnaryClient()
        for iteration in range(self.local_ep):
            len_batch = len(self.ldr_train)
            for batch_idx, (images, labels) in enumerate(self.ldr_train):
                print(f"Running batch idx: {batch_idx}")
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer_client.zero_grad()
                # ---------forward prop-------------
                fx = net(images)
                client_fx = fx.clone().detach().requires_grad_(True)

                # print(type(client_fx))
                # print(type(labels))

                buff_client_fx = io.BytesIO()
                torch.save(client_fx, buff_client_fx)
                buff_client_fx.seek(0)

                buff_labels = io.BytesIO()
                torch.save(labels, buff_labels)
                buff_labels.seek(0)

                request = {'message': f"Client:{self.CLIENT_ID} CALLING",
                           'model_request_client_fx': buff_client_fx.read(),
                           "model_request_labels": buff_labels.read(),
                           "iteration": iteration,
                           "loc_epochs": self.local_ep,
                           "idx": self.CLIENT_ID,
                           "len_batch": len_batch,
                           "epochs": self.epochs,
                           "epoch": self.epoch
                           }

                # result = main_client_grpc.get_url(**request)
                message = pb2.MainServerMessageRequest(**request)
                results = main_client_grpc.get_stub().GetMainServerResponse(message)
                concatted_bytes = b""
                for result in results:
                    # print(MessageToDict(result).keys())
                    dict_obj = MessageToDict(result)
                    model_response_byte_string = base64.b64decode(
                        dict_obj["modelResponse"])

                    concatted_bytes = concatted_bytes + model_response_byte_string
                    print(
                        f"Received bytes from main server: {len(concatted_bytes)}")
                    accuracy = dict_obj['accuracy']
                    loss = dict_obj['loss']

                # Store batch-level accuracy and loss
                global_acc_train_list.append(accuracy)
                global_loss_train_list.append(loss)

                self.batch_acc_train_list.append(accuracy)
                self.batch_loss_train_list.append(loss)                

                # Assuming 'tensor_bytes' contains the byte representation of the tensor
                dfx = torch.load(io.BytesIO(concatted_bytes))

                # Sending activations to server and receiving gradients from server
                # dfx = train_main_server(client_fx, labels, iter, self.local_ep, self.idx, len_batch)

                # print(type(dfx))

                # --------backward prop -------------
                fx.backward(dfx)
                optimizer_client.step()
            
                self.plot_training_progress()

            # prRed('Client{} Train => Epoch: {}'.format(self.idx, ell))

        # close the channel to avoid overloading the server
        main_client_grpc.close_channel()
        return net.state_dict(), self.batch_acc_train_list, self.batch_loss_train_list
    
    def plot_training_progress(self):
        """Plots and saves the training accuracy and loss"""
        plot_dir = "plots_client"
        os.makedirs(plot_dir, exist_ok=True)

        fig, ax1 = plt.subplots()

        ax1.set_xlabel("Batch")
        ax1.set_ylabel("Accuracy", color="tab:blue")
        ax1.plot(global_acc_train_list, label="Training Accuracy", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")

        ax2 = ax1.twinx()
        ax2.set_ylabel("Loss", color="tab:red")
        ax2.plot(global_loss_train_list, label="Training Loss", color="tab:red", linestyle="dashed")
        ax2.tick_params(axis="y", labelcolor="tab:red")

        plt.title(f"Training Accuracy and Loss per Batch")
        fig.tight_layout()

        plot_path = os.path.join(plot_dir, "Train_Acc_Loss_plot.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig)  # Close figure to prevent memory leaks

    def evaluate_local(self, net, ell):
        net.eval()
        main_client_grpc = MainServerUnaryClient()
        with torch.no_grad():
            len_batch = len(self.ldr_test)
            for batch_idx, (images, labels) in enumerate(self.ldr_test):
                images, labels = images.to(self.device), labels.to(self.device)
                # ---------forward prop-------------
                fx = net(images)

                buff_client_fx = io.BytesIO()
                torch.save(fx, buff_client_fx)
                buff_client_fx.seek(0)

                buff_labels = io.BytesIO()
                torch.save(labels, buff_labels)
                buff_labels.seek(0)
                string_response_message = f'Client: sending activations'

                request = {'message': string_response_message,
                           'model_request_client_fx': buff_client_fx.read(),
                           'model_request_labels': buff_labels.read(),
                           "idx": self.CLIENT_ID,
                           "len_batch": len_batch,
                           "ell": ell,
                           "epochs": self.epochs,
                           "epoch": self.epoch
                           }
                result = main_client_grpc.get_main_server_evaluation_response(
                    **request)
                dict_obj = MessageToDict(result)
                testAccuracy = dict_obj['testAccuracy']
                testLoss = dict_obj['testLoss']

                print(dict_obj.keys())
                self.batch_acc_test_list.append(testAccuracy)
                self.batch_loss_test_list.append(testLoss)
                # Sending activations to server
                # evaluate_main_server(fx, labels, self.idx, len_batch, ell)

            # prRed('Client{} Test => Epoch: {}'.format(self.idx, ell))

        return self.batch_acc_test_list,  self.batch_loss_test_list


# ==============================================================
# Custom dataset preparation to Pytorch format
class SkinData(Dataset):
    def __init__(self, df, transform=None):

        self.df = df
        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        X = Image.open(self.df['path'][index]).resize((64, 64))
        y = torch.tensor(int(self.df['target'][index]))

        if self.transform:
            X = self.transform(X)

        return X, y


class FedUnaryClient(object):
    """
    Normal Client for gRPC functionality
    """

    def __init__(self):
        self.host = FED_SERVER_IP
        self.server_port = FED_SERVER_PORT

        # instantiate a channel
        self.channel = grpc.insecure_channel('{}:{}'.format(self.host, self.server_port))

        # bind the client and the server
        self.stub = pb2_grpc.UnaryStub(self.channel)

    def get_fed_server_response(self, message, model_request, unique_id, acc_train_collect_user, loss_train_collect_user,acc_test_collect_user, loss_test_collect_user, client_id, epoch, epochs):
        """
        Client function to call the rpc for GetServerResponse
        """
        message = pb2.FedMessageRequest(message=message, model_request=model_request, unique_id=unique_id,
                                        acc_train_collect_user=acc_train_collect_user,
                                        loss_train_collect_user=loss_train_collect_user,
                                        acc_test_collect_user=acc_test_collect_user,
                                        loss_test_collect_user=loss_test_collect_user,
                                        client_id=client_id, epoch=epoch,
                                        epochs=epochs)
        # print(f'Client Message is: {message}')
        return self.stub.GetFedServerResponse(message)


class PreFedMaliciousUnaryClient(object):
    """
   Malicious Client for gRPC functionality 
    """

    def __init__(self):
        self.host = MALICIOUS_PRE_FED_SERVER_IP
        self.server_port = MALICIOUS_PRE_FED_SERVER_PORT

        # instantiate a channel
        self.channel = grpc.insecure_channel('{}:{}'.format(self.host, self.server_port))

        # bind the client and the server
        self.stub = pb2_grpc.UnaryStub(self.channel)

    def get_pre_fed_server_response(self, message, model_request):
        """
        Client function to call the rpc for GetServerResponse
        """
        message = pb2.PreFedMessageRequest(
            message=message, model_request=model_request)
        # print(f'Client Message is: {message}')
        return self.stub.GetFedServerResponse(message)


class MainServerUnaryClient(object):
    """
    Client for gRPC functionality that calls the main server
    """

    def __init__(self):
        self.host = MAIN_SERVER_IP
        self.server_port = MAIN_SERVER_PORT
        MAX_MESSAGE_LENGTH = 10 * 1024 * 1024
        # instantiate a channel
        self.channel = grpc.insecure_channel(
            '{}:{}'.format(self.host, self.server_port, options=[
                ('grpc.max_message_length', MAX_MESSAGE_LENGTH),
                ('grpc.max_send_message_length', MAX_MESSAGE_LENGTH),
                ('grpc.max_receive_message_length', MAX_MESSAGE_LENGTH),
            ],))

        # bind the client and the server
        self.stub = pb2_grpc.UnaryStub(self.channel)

    def get_stub(self):
        return self.stub

    def close_channel(self):
        try:
            self.channel.close()
            print("Successfully closed connection")
        except grpc.RpcError as e:
            print("Error closing channel:", e)

    def get_main_server_evaluation_response(self, **message):
        """
        Client function to call the rpc for GetServerResponse
        """

        # print(message["iteration"])
        # print(message["epoc"])
        # print(message["idx"])
        # print(message["len_batch"])

        message = pb2.MainServerEvaluateMessageRequest(**message)
        # print(f'Client Message is: {message}')
        return self.stub.GetMainServerEvaluateResponse(message)


def generate_save_plot(CLIENT_ID, epoch, values_to_plot, title, xlabel, ylabel, type_of_graph):
    # Generate x values (e.g., epoch numbers or iteration steps)
    # Set the Agg backend (for saving plots without GUI)
    plt.switch_backend('Agg')
    x_values = range(1, len(values_to_plot) + 1)

    # Create a plot
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, values_to_plot, marker='o', linestyle='-', color='b')

    # Add title and labels
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    # Add grid
    plt.grid(True)

    # Show the plot
    plt.show()

    # Define the folder where you want to save the plot
    folder_path = './plots'

    # Ensure the folder exists
    os.makedirs(folder_path, exist_ok=True)

    # Define the full file path to save the plot
    file_path = os.path.join(
        folder_path, f'client_id_{CLIENT_ID}_epoch_{epoch}_{type_of_graph}_plot.png')

    # Save the plot to a file
    plt.savefig(file_path)  # Save the plot as an image


def run_model(CLIENT_ID, net_glob_client, dataset_train, dataset_test, dict_users, dict_users_test, epoch, unique_id, epochs):

    now = datetime.datetime.now()
    print("start time {}", now)
    start = time.time()
    client_local_model = Client(net_glob_client, CLIENT_ID, lr, device, dataset_train=dataset_train, dataset_test=dataset_test,
                                idxs=dict_users[str(CLIENT_ID)], idxs_test=dict_users_test[str(CLIENT_ID)], epoch=epoch, epochs=epochs)
    # Training ------------------
    w_client, batch_acc_train_list, batch_loss_train_list = client_local_model.train_local(
        net=copy.deepcopy(net_glob_client).to(device))
    # it has accuracy for one batch
    acc_avg_train = sum(batch_acc_train_list)/len(batch_acc_train_list)
    loss_avg_train = sum(batch_loss_train_list)/len(batch_loss_train_list)

    acc_train_collect_user.append(acc_avg_train)
    loss_train_collect_user.append(loss_avg_train)

    # generate plots
    # generate_save_plot(CLIENT_ID, epoch, acc_train_collect_user,
    #                    "Model Accuracies over time", "Epoch", "Accuracy", "accuracy")
    # generate_save_plot(CLIENT_ID, epoch, loss_train_collect_user,
    #                    "Model Loss over time", "Epoch", "Loss", "loss")

    prRed('Client{} ##### Train => Completed Epoch: {} \tAcc: {:.3f} \tLoss: {:.4f}'.format(
        CLIENT_ID, epoch, acc_avg_train, loss_avg_train))

    # Testing -------------------
    batch_acc_test_list, batch_loss_test_list = client_local_model.evaluate_local(net=copy.deepcopy(
        net_glob_client).to(device), ell=CLIENT_ID)

    acc_avg_test = sum(batch_acc_test_list)/len(batch_acc_test_list)
    loss_avg_test = sum(batch_loss_test_list)/len(batch_loss_test_list)

    acc_test_collect_user.append(acc_avg_test)
    loss_test_collect_user.append(loss_avg_test)

    # --------------Calling fed server
    buff = io.BytesIO()
    torch.save(w_client, buff)
    buff.seek(0)
    fed_client_grpc = FedUnaryClient()
    request = {'message': f"Client:{CLIENT_ID} CALLING",
               'model_request': buff.read(),
               "unique_id": unique_id,
               'acc_train_collect_user': acc_train_collect_user,
               'loss_train_collect_user': loss_train_collect_user,
               'acc_test_collect_user':acc_test_collect_user,
               'loss_test_collect_user':loss_test_collect_user,
               'client_id': CLIENT_ID,
               'epoch': epoch,
               'epochs': epochs
               }

    if CLIENT_ID in MALICIOUS_CLIENTS:
        buff.seek(0)
        prefed_client_grpc = PreFedMaliciousUnaryClient()

        prefed_request = {'message': f"Client:{CLIENT_ID} CALLING",
                          'model_request': buff.read()
                          }
        prefed_result = prefed_client_grpc.get_pre_fed_server_response(
            **prefed_request)

        prefed_model_response_bytes = io.BytesIO(
            base64.b64decode(MessageToDict(prefed_result)["modelResponse"]))
        prefed_model_response_bytes.seek(0)
        print("Successfully called PRE FED SERVER******************")
        request = {'message': f"Client:{CLIENT_ID} CALLING",
                   'model_request': prefed_model_response_bytes.read(),
                   "unique_id": unique_id,
                   'acc_train_collect_user': acc_train_collect_user,
                   'loss_train_collect_user': loss_train_collect_user,
                   'acc_test_collect_user':acc_test_collect_user,
                   'loss_test_collect_user':loss_test_collect_user,
                   'client_id': CLIENT_ID,
                   'epoch': epoch,
                   'epochs': epochs}

    result = fed_client_grpc.get_fed_server_response(**request)
    dict_obj = MessageToDict(result)
    print(dict_obj.keys())
    model_response_byte_string = dict_obj["modelResponse"]
    # print(type(model_response_byte_string))
    model_response_bytes = base64.b64decode(model_response_byte_string)
    # print(type(model_response_bytes))
    # print(model_response_bytes)
    # Assuming 'tensor_bytes' contains the byte representation of the tensor
    received_state_avg_from_server = torch.load(
        io.BytesIO(model_response_bytes))
    net_glob_client.load_state_dict(received_state_avg_from_server)

    end = time.time()
    print("time taken by client {} - {} seconds", CLIENT_ID, (end - start)/60)

    return dict_obj["uniqueId"]


if __name__ == '__main__':
    """Load the config file which contains all the ports etc defined """
    CLIENT_ID = int(sys.argv[1])
    absolute_path = os.path.dirname(__file__)
    config_file = open("config.json")
    config_json = json.load(config_file)
    # fed server ip and port
    FED_SERVER_IP = config_json["FED_SERVER_IP"]
    FED_SERVER_PORT = config_json["FED_SERVER_PORT"]

    # malicious server ip and port
    MALICIOUS_PRE_FED_SERVER_IP = config_json["MALICIOUS_PRE_FED_SERVER_IP"]
    MALICIOUS_PRE_FED_SERVER_PORT = config_json["MALICIOUS_PRE_FED_SERVER_PORT"]

    # main server ip and port
    MAIN_SERVER_IP = config_json["CLIENTS_AND_SERVER_IP"][str(CLIENT_ID)]
    MAIN_SERVER_PORT = config_json["CLIENTS_AND_PORTS"][str(CLIENT_ID)]
    epochs = config_json["EPOCHS"]
    MALICIOUS_CLIENTS = config_json["MALICIOUS_CLIENTS"]
    # =====================================================================================================
    #                           Client-side Model definition
    # =====================================================================================================
    net_glob_client = ResNet18_client_side()

    net_glob_client.to(device)
    print("#############################################")
    print("client side definition")
    print(net_glob_client)
    print("#############################################")

    # ------------ Training And Testing -----------------
    net_glob_client.train()
    # copy weights
    w_glob_client = net_glob_client.state_dict()

    # load model fromat dataset
    dataset_train = torch.load('./prepared_data/dataset_train.pt', weights_only=False)
    dataset_test = torch.load('./prepared_data/dataset_test.pt', weights_only=False)

    # load the data indices random assigned to each user for train and test purpose
    # this simulates as if each client(hospital) has its own data
    with open('./prepared_data/dict_users.json', 'r') as file:
        dict_users = json.load(file)
    with open('./prepared_data/dict_users_test.json', 'r') as file:
        dict_users_test = json.load(file)

    for epoch in range(epochs):
        # epoch = 0 then send a None Unique Id for server to generate a new one
        if epoch == 0:
            unique_id = "GENERATE_NEW"
            print(" unique_id  = Sending GENERATE_NEW ")
        else:
            # use the one recvieved from server
            unique_id = server_received_unique_id
            print("Sending Received from server")
            print(unique_id)

        # run_model(idx, net_glob_client, dataset_train, dataset_test, dict_users, dict_users_test, epoch, unique_id):
        server_received_unique_id = run_model(
            CLIENT_ID, net_glob_client, dataset_train, dataset_test, dict_users, dict_users_test, epoch, unique_id, epochs)

    # ==============================================================================

    print("Training and Evaluation completed!")

    # ===============================================================================
