import platform
from google.protobuf.json_format import MessageToDict
import grpc
from concurrent import futures
import time
import distributed_system_pb2_grpc as pb2_grpc
import distributed_system_pb2 as pb2
import torch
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


from time import sleep
import json
import math
import sys
import io
import base64
import copy
import sys

matplotlib.use('Agg')

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.mps.manual_seed(SEED)


num_users = 3
epochs = 2  # originally 200
frac = 1        # participation of clients; if 1 then 100% clients participate in SFLV2
lr = 0.0001

if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    print(torch.cuda.get_device_name(0))


# ===================================================================
program = "SFLV2 ResNet18 on HAM10000"
# this is to identify the program in the slurm outputs files
print(f"---------{program}----------")


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Using platform.system()
os_system = platform.system()

if os_system == 'Linux':
    print("The operating system is Linux.")
elif os_system == 'Darwin':  # macOS returns 'Darwin'
    print("The operating system is macOS.")
    device = torch.device('mps' if torch.mps.is_available() else 'cpu')
else:
    print(f"The operating system is {os_system}.")


print("Device Used:", device.type)

# To print in color -------test/train of the client side


def prRed(skk): print("\033[91m {}\033[00m" .format(skk))


def prGreen(skk): print("\033[92m {}\033[00m" .format(skk))


# = == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == == =
#                           Server-side Model definition
# =====================================================================================================
# Model at server side


class Baseblock(nn.Module):
    expansion = 1

    def __init__(self, input_planes, planes, stride=1, dim_change=None):
        super(Baseblock, self).__init__()
        self.conv1 = nn.Conv2d(input_planes, planes,
                               stride=stride, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, stride=1,
                               kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dim_change = dim_change

    def forward(self, x):
        res = x
        output = F.relu(self.bn1(self.conv1(x)))
        output = self.bn2(self.conv2(output))

        if self.dim_change is not None:
            res = self.dim_change(res)

        output += res
        output = F.relu(output)

        return output


class ResNet18_server_side(nn.Module):
    """ Server side model ReseNet18 on whcih client trains its data"""
    def __init__(self, block, num_layers, classes):
        super(ResNet18_server_side, self).__init__()
        self.input_planes = 64
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
        )

        self.layer4 = self._layer(block, 128, num_layers[0], stride=2)
        self.layer5 = self._layer(block, 256, num_layers[1], stride=2)
        self.layer6 = self._layer(block, 512, num_layers[2], stride=2)
        self. averagePool = nn.AvgPool2d(kernel_size=7, stride=1)
        self.fc = nn.Linear(512 * block.expansion, classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _layer(self, block, planes, num_layers, stride=2):
        dim_change = None
        if stride != 1 or planes != self.input_planes * block.expansion:
            dim_change = nn.Sequential(nn.Conv2d(self.input_planes, planes*block.expansion, kernel_size=1, stride=stride),
                                       nn.BatchNorm2d(planes*block.expansion))
        netLayers = []
        netLayers.append(block(self.input_planes, planes,
                         stride=stride, dim_change=dim_change))
        self.input_planes = planes * block.expansion
        for i in range(1, num_layers):
            netLayers.append(block(self.input_planes, planes))
            self.input_planes = planes * block.expansion

        return nn.Sequential(*netLayers)

    def forward(self, x):
        out2 = self.layer3(x)
        # adding the resudial inputs -- downsampling not required in this layer
        out2 = out2 + x
        x3 = F.relu(out2)

        x4 = self. layer4(x3)
        x5 = self.layer5(x4)
        x6 = self.layer6(x5)

        # x7 = F.avg_pool2d(x6, 1)
        # x8 = x7.view(x7.size(0), -1)
        x7 = F.avg_pool2d(x6, kernel_size=x6.size()[2:])
        x8 = x7.view(x7.size(0), -1)
        y_hat = self.fc(x8)

        return y_hat


# =====================================================================================================
#                           core model Server-side Model definition
# =====================================================================================================
net_glob_server = ResNet18_server_side(
    Baseblock, [2, 2, 2], 7)  # 7 is my numbr of classes
# if torch.cuda.device_count() > 1:
#     print("We use", torch.cuda.device_count(), "GPUs")
#     net_glob_server = nn.DataParallel(net_glob_server)   # to use the multiple GPUs
print("#############################################")
print("Server side Model definition")
net_glob_server
print(net_glob_server)
print("#############################################")

# For Server Side Loss and Accuracy
loss_train_collect = []
acc_train_collect = []
loss_test_collect = []
acc_test_collect = []
batch_acc_train = []
batch_loss_train = []
batch_acc_test = []
batch_loss_test = []

criterion = nn.CrossEntropyLoss()
count1 = 0
count2 = 0


# ====================================================================================================
#                                  Core model Server Side Programs
# ====================================================================================================


def calculate_accuracy(fx, y):
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = 100.00 * correct.float()/preds.shape[0]
    return acc


# to print train - test together in each round-- these are made global
acc_avg_all_user_train = 0
loss_avg_all_user_train = 0
loss_train_collect_user = []
acc_train_collect_user = []
loss_test_collect_user = []
acc_test_collect_user = []


# client idx collector
idx_collected_client_ids = []
l_epoch_check = False
fed_check = False

# Server-side function associated with Training


def generate_save_plot(CLIENT_ID, epoch, values_to_plot, title, xlabel, ylabel, type_of_graph):
    # Generate x values (e.g., epoch numbers or iteration steps)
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


def train_main_server(fx_client, y, l_epoch_counter, l_epoch, CLIENT_ID, len_batch, epoch, epochs):
    global net_glob_server, criterion, device, batch_acc_train, batch_loss_train, l_epoch_check, fed_check
    global loss_train_collect, acc_train_collect, count1, acc_avg_all_user_train, loss_avg_all_user_train, idx_collected_client_ids
    global loss_train_collect_user, acc_train_collect_user, lr

    print("###############################")
    print(f"Train l_epoch_counter: {l_epoch_counter}")
    print(f"Train l_epoch: {l_epoch}")
    print(f"Train CLIENT_ID: {CLIENT_ID}")
    print(f"Train len_batch: {len_batch}")
    print(f"Train epoch: {epoch}")
    print(f"Train epochs: {epochs}")

    print("###############################")
    net_glob_server.train()
    optimizer_server = torch.optim.Adam(net_glob_server.parameters(), lr=lr)
    print("##### reached train")
    # train and update
    optimizer_server.zero_grad()

    fx_client = fx_client
    y = y

    # ---------forward prop-------------
    fx_server = net_glob_server(fx_client)

    # calculate loss
    loss = criterion(fx_server, y)
    # calculate accuracy
    acc = calculate_accuracy(fx_server, y)
    print("##### reached accuracy")
    # --------backward prop--------------
    loss.backward()
    dfx_client = fx_client.grad.clone().detach()
    optimizer_server.step()

    batch_loss_train.append(loss.item())
    batch_acc_train.append(acc.item())
    print("##### reached backward")
    # server-side model net_glob_server is global so it is updated automatically in each pass to this function

    # count1: to track the completion of the local batch associated with one client
    count1 += 1
    if count1 == len_batch:
        # it has accuracy for one batch
        acc_avg_train = sum(batch_acc_train)/len(batch_acc_train)
        loss_avg_train = sum(batch_loss_train)/len(batch_loss_train)

        batch_acc_train = []
        batch_loss_train = []
        count1 = 0

        prRed('Client{} ##### Train => Local Epoch: {} \tAcc: {:.3f} \tLoss: {:.4f}'.format(
            CLIENT_ID, l_epoch_counter, acc_avg_train, loss_avg_train))

        # If one local epoch is completed, after this a new client will come
        if l_epoch_counter == l_epoch-1:
            print("*********** Generating plots for accurancy and loss **************")
            # to evaluate_server function - to check local epoch has completed or not
            l_epoch_check = True

            # we store the last accuracy in the last batch of the epoch and it is not the average of all local epochs
            # this is because we work on the last trained model and its accuracy (not earlier cases)

            # print("accuracy = ", acc_avg_train)
            acc_avg_train_all = acc_avg_train
            loss_avg_train_all = loss_avg_train

            # accumulate accuracy and loss for each new user
            acc_train_collect_user.append(acc_avg_train_all)
            loss_train_collect_user.append(loss_avg_train_all)

            # generate plots
            # generate_save_plot(CLIENT_ID, epoch, acc_train_collect_user,"Model Accuracies over time", "Epoch", "Accuracy", "accuracy")
            # generate_save_plot(CLIENT_ID, epoch, loss_train_collect_user,"Model Loss over time", "Epoch", "Loss", "loss")

            # collect the id of each new user
            if CLIENT_ID not in idx_collected_client_ids:
                idx_collected_client_ids.append(CLIENT_ID)
                # print(idx_collect)

        # This is to check if all users are served for one round --------------------
        if len(idx_collected_client_ids) == num_users:
            # to evaluate_server function  - to check fed check has hitted
            fed_check = True
            # all users served for one round ------------------------- output print and update is done in evaluate_server()
            # for nicer display

            idx_collected_client_ids = []

            acc_avg_all_user_train = sum(
                acc_train_collect_user)/len(acc_train_collect_user)
            loss_avg_all_user_train = sum(
                loss_train_collect_user)/len(loss_train_collect_user)

            loss_train_collect.append(loss_avg_all_user_train)
            acc_train_collect.append(acc_avg_all_user_train)

            acc_train_collect_user = []
            loss_train_collect_user = []

    print("##### return of client")
    # send gradients to the client
    return dfx_client, acc.item(), loss.item()

# Server-side functions associated with Testing


def evaluate_main_server(fx_client, y, idx, len_batch, ell, epoch, epochs):
    global net_glob_server, criterion, batch_acc_test, batch_loss_test
    global loss_test_collect, acc_test_collect, count2, num_users, acc_avg_train_all, loss_avg_train_all, l_epoch_check, fed_check
    global loss_test_collect_user, acc_test_collect_user, acc_avg_all_user_train, loss_avg_all_user_train
    print(f"Test epoch: {epoch}")
    print(f"Test epochs: {epochs}")
    net_glob_server.eval()

    with torch.no_grad():
        fx_client = fx_client
        y = y
        # ---------forward prop-------------
        fx_server = net_glob_server(fx_client)

        # calculate loss
        loss = criterion(fx_server, y)
        # calculate accuracy
        acc = calculate_accuracy(fx_server, y)

        batch_loss_test.append(loss.item())
        batch_acc_test.append(acc.item())

        count2 += 1
        if count2 == len_batch:
            acc_avg_test = sum(batch_acc_test)/len(batch_acc_test)
            loss_avg_test = sum(batch_loss_test)/len(batch_loss_test)

            batch_acc_test = []
            batch_loss_test = []
            count2 = 0

            prGreen('Client{} Test => \tAcc: {:.3f} \tLoss: {:.4f}'.format(
                idx, acc_avg_test, loss_avg_test))

            # if a local epoch is completed
            if l_epoch_check:
                l_epoch_check = False

                # Store the last accuracy and loss
                acc_avg_test_all = acc_avg_test
                loss_avg_test_all = loss_avg_test

                loss_test_collect_user.append(loss_avg_test_all)
                acc_test_collect_user.append(acc_avg_test_all)

            # if all users are served for one round ----------
            if fed_check:
                fed_check = False

                acc_avg_all_user = sum(
                    acc_test_collect_user)/len(acc_test_collect_user)
                loss_avg_all_user = sum(
                    loss_test_collect_user)/len(loss_test_collect_user)

                loss_test_collect.append(loss_avg_all_user)
                acc_test_collect.append(acc_avg_all_user)
                acc_test_collect_user = []
                loss_test_collect_user = []

                print("====================== SERVER V1==========================")
                print(' Train: Round {:3d}, Avg Accuracy {:.3f} | Avg Loss {:.3f}'.format(
                    ell, acc_avg_all_user_train, loss_avg_all_user_train))
                print(' Test: Round {:3d}, Avg Accuracy {:.3f} | Avg Loss {:.3f}'.format(
                    ell, acc_avg_all_user, loss_avg_all_user))
                print("==========================================================")

    return acc.item(), loss.item()


class MainUnaryService(pb2_grpc.UnaryServicer):
    """
    gRPC main class on server side
    NOTE: grpc converts fields with underscores into camel case
    mode_request_client_fx into modelRequestClientFx
    """

    def __init__(self, *args, **kwargs):
        pass

    def GetMainServerEvaluateResponse(self, request, context):
        """ Client calls this method for evaluating the trained model"""
        # get the string from the incoming request
        dict_obj = MessageToDict(request)
        model_request_byte_string = dict_obj["modelRequestClientFx"]
        print(f"Request : {model_request_byte_string}")
        model_request_bytes = base64.b64decode(model_request_byte_string)
        model_request_client_fx = torch.load(io.BytesIO(model_request_bytes))

        model_request_labels_byte_string = dict_obj["modelRequestLabels"]
        # print(model_request_byte_string)
        model_request_labels_bytes = base64.b64decode(model_request_labels_byte_string)
        model_request_labels = torch.load(io.BytesIO(model_request_labels_bytes))
        ell = dict_obj["ell"]
        idx = dict_obj["idx"]
        len_batch = dict_obj["lenBatch"]
        epochs = dict_obj["epochs"]
        epoch = dict_obj["epoch"]
        # evaluate the model
        test_accuracy, test_loss = evaluate_main_server(model_request_client_fx, model_request_labels, idx, len_batch, ell, epoch, epochs)
        print("prepared evaluation response")

        string_response_message = f'Evaluation response'

        # make sure loss and acurancy are not none else set them to 0
        if np.isnan(test_loss):
            test_loss = 1.0
        if np.isnan(test_accuracy):
            test_accuracy = 1.0

        result = {'message': string_response_message, 'received': True,
                  'test_accuracy': test_accuracy, 'test_loss': test_loss}
        print("sending response")
        print("------------------------------------------------------------")
        print("------ Main Server: Evaluation complete -------")
        print("------------------------------------------------------------")
        return pb2.MainServerEvaluateMessageResponse(**result)

    def GetMainServerResponse(self, request, context):
        """ Client calls this method for the training of model"""
        # get the string from the incoming request
        dict_obj = MessageToDict(request)
        print(dict_obj["iteration"])
        model_request_byte_string = dict_obj["modelRequestClientFx"]
        #print(model_request_byte_string)
        model_request_bytes = base64.b64decode(model_request_byte_string)
        model_request_client_fx = torch.load(io.BytesIO(model_request_bytes))

        model_request_labels_byte_string = dict_obj["modelRequestLabels"]
        # print(model_request_byte_string)
        model_request_labels_bytes = base64.b64decode(model_request_labels_byte_string)
        model_request_labels = torch.load(io.BytesIO(model_request_labels_bytes))
        iteration_of_local_epoch = dict_obj["iteration"]
        loc_epoch = dict_obj["locEpochs"]
        CLIENT_ID = dict_obj["idx"]
        len_batch = dict_obj["lenBatch"]
        epochs = dict_obj["epochs"]
        epoch = dict_obj["epoch"]

        # Sending activations to server and receiving gradients from server
        # train_main_server(fx_client, y, l_epoch_count, l_epoch, idx, len_batch)
        dfx, accuracy, loss = train_main_server(model_request_client_fx, model_request_labels,iteration_of_local_epoch, loc_epoch, CLIENT_ID, len_batch, epoch, epochs)

        print("###### after return")
        buff = io.BytesIO()
        torch.save(dfx, buff)
        buff.seek(0)

        # make sure loss and accuracy are not none else set them to 0
        if np.isnan(loss):
            loss = 1.0
        if np.isnan(accuracy):
            accuracy = 1.0

        print("prepared response")
        string_response_message = f'dfx'
        size_of_buffer = buff.getbuffer().nbytes  # Get actual size of data in buffer
        size_of_chunk = 4000_000  # 4MB per chunk
        print(f"buffer size is {size_of_buffer} ")
        print(f"buffer pos is {buff.tell()} ")
        # for large data to be sent over the pipe we have to do chunking given the 4 MB messaging limit
        i = 0
        # Loop over the chunks and send each one
        while (True):
            if buff.tell() < size_of_buffer and size_of_buffer - buff.tell() > 4000_000:
                chunk_data = buff.read(size_of_chunk)

                # print("model_response:", chunk_data)

                result = {
                    'message': string_response_message,
                    'received': True,
                    'model_response': chunk_data,
                    'accuracy': accuracy,
                    'loss': loss
                }

                message = pb2.MainServerMessageResponse(**result)

                print(
                    f"sending response {i} and buff size {size_of_buffer} buff pos {buff.tell()}")

                i = i + 1
                yield message
            else:

                chunk_data = buff.read()

                result = {
                    'message': string_response_message,
                    'received': True,
                    'model_response': chunk_data,
                    'accuracy': accuracy,
                    'loss': loss

                }

                message = pb2.MainServerMessageResponse(**result)

                print(
                    f"sending FINAL response {i} and buff size {size_of_buffer} buff pos {buff.tell()}")
                print("------------------------------------------------------------")
                print("------ Main Server: Ran the model iteration -------")
                print("------------------------------------------------------------")
                yield message
                break


def serve(server_ip, port):
    MAX_MESSAGE_LENGTH = 50 * 1024 * 1024  # 16mb
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10),
                         options=[
        # ('grpc.max_message_length', 10 * 1024 * 1024),
        # ('grpc.max_send_message_length', 10 * 1024 * 1024),
        ('grpc.max_receive_message_length', MAX_MESSAGE_LENGTH),
    ],)
    print(f"MAIN SERVER Running on ip: {server_ip} - port: {port}")
    pb2_grpc.add_UnaryServicer_to_server(MainUnaryService(), server)
    server.add_insecure_port(f'{server_ip}:{port}')
    server.start()
    server.wait_for_termination()


if __name__ == '__main__':
    absolute_path = os.path.dirname(__file__)
    config_file = open("config.json")
    config_json = json.load(config_file)
    CLIENT_ID = int(sys.argv[1])
    MAIN_SERVER_IP = config_json["CLIENTS_AND_SERVER_IP"][str(CLIENT_ID)]
    MAIN_SERVER_PORT = config_json["CLIENTS_AND_PORTS"][str(CLIENT_ID)]
    serve(MAIN_SERVER_IP, MAIN_SERVER_PORT)
