import grpc
from concurrent import futures
import time
import distributed_system_pb2_grpc as pb2_grpc
import distributed_system_pb2 as pb2
import torch
from google.protobuf.json_format import MessageToDict
import io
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
import json
import sys
from functools import cmp_to_key

tensors = {
    "embeddings": torch.zeros((2, 2)),
    "labels": torch.zeros((2, 2)),
}

buff = io.BytesIO()
torch.save(tensors, buff)
buff.seek(0)
w_locals_client = []


# ====================================================================================================
#                                  FED Server Side Programs
# ====================================================================================================
# Federated averaging: FedAvg

unique_id_of_clients = []
acc_metrics_for_macawed = []

def generate_unique_id():
    """Assign a unique id to each customer. A kind of primary key"""
    print("Generating unique id")
    unique_id = datetime.datetime.now()
    unique_id = "CLIENT-" + unique_id.strftime("%Y-%m-%d-%H%-M%-S")
    print(unique_id)
    unique_id_of_clients.append(unique_id)
    return unique_id


def FedAvg(w):
    """ The core logic that does the averaging of M/L weights received from clients"""
    w_avg = copy.deepcopy(w[len(w)-1])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k].cpu()
        w_avg[k] = torch.div(w_avg[k].cpu(), len(w)).cpu()
    return w_avg


def calculate_accuracy(fx, y):
    """Calculates accuracy of  model"""
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = 100.00 * correct.float()/preds.shape[0]
    return acc


def compare(item1, item2):
    """ Comparator to sort ML weights data"""
    return item1['layer2.4.weight'][0] - item2['layer2.4.weight'][0]

def tr_mean(n_attackers):
    sorted_updates = sorted(w_locals_client, key=cmp_to_key(compare))
    if n_attackers:
        return sorted_updates[n_attackers:-n_attackers]
    else:
        return sorted_updates

class FedUnaryService(pb2_grpc.UnaryServicer):
    """GRPC class implementation which contains method that enable a gRPC unary communication among fed server and clients"""
    def __init__(self, *args, **kwargs):
        pass

    def GetFedServerResponse(self, request, context):
        """Method called by clients to get the averaged weights from FED server"""
        # print(acc_loss_dict)
        # get the string from the incoming request
        dict_obj = MessageToDict(request)

        print(dict_obj.keys())
        message = dict_obj["message"]
        # print(dict_obj["uniqueId"])
        print(message)
        # add received client loss and accuracy
        CLIENT_ID = dict_obj["clientId"]
        epoch = dict_obj["epoch"]
        epochs = dict_obj["epochs"]
        train_acc_dict[CLIENT_ID] = dict_obj["accTrainCollectUser"]
        train_loss_dict[CLIENT_ID] = dict_obj["lossTrainCollectUser"]
        test_acc_dict[CLIENT_ID] = dict_obj["accTestCollectUser"]
        test_loss_dict[CLIENT_ID] = dict_obj["lossTestCollectUser"]

        try:
            model_request_byte_string = dict_obj["modelRequest"]
            # print(model_request_byte_string)
            model_request_bytes = base64.b64decode(model_request_byte_string)
            w_client = torch.load(io.BytesIO(model_request_bytes))
            # print(w_client)
            
            config_file = open("config.json")
            config_json = json.load(config_file)
            if(CLIENT_ID not in config_json["ISOLATED_CLIENTS"]):
                w_locals_client.append(copy.deepcopy(w_client))
            # After serving all clients for its local epochs------------
            # Federation process at Client-Side------------------------
        except:
            print("an error ocurred on line 142-147")

        try:
            # Do Trimmed Mean AGR on client weights
            w_locals_client_defended = w_locals_client
            if len(w_locals_client_defended) > 1:
                w_locals_client_defended = tr_mean(
                    int(0.3*len(w_locals_client)))
                # w_locals_client_defended = multi_krum(1, False)

        except:
            print(
                "Error ************ :An exception occurred in calling local client defended")
        # print(w_locals_client_defended)

        for i in range(len(w_locals_client_defended)):
            for k in w_locals_client_defended[i].keys():
                w_locals_client_defended[i][k] = w_locals_client_defended[i][k].cpu(
                )

        try:
            w_glob_client = FedAvg(w_locals_client_defended)
        except Exception as e:
            print("Error in FedAvg on line 164")
            print(e)

        buff = io.BytesIO()
        torch.save(w_glob_client, buff)
        buff.seek(0)
        print("prepared response")
        string_response_message = f'Server: sending weights'
        # check if unique_id is sent by client else DENY ACCESS
        if "uniqueId" in dict_obj:
            # if sent null, generate new one
            if dict_obj["uniqueId"] == "GENERATE_NEW":
                print("Generating new uniqueId")
                unique_id_new = generate_unique_id()
                result = {'message': string_response_message, 'received': True,
                          'model_response': buff.read(), 'unique_id': unique_id_new}
            else:
                if dict_obj["uniqueId"] in unique_id_of_clients:
                    print("****************** Client Exists *****************")
                    result = {'message': string_response_message, 'received': True,
                              'model_response': buff.read(), 'unique_id': dict_obj["uniqueId"]}
                else:
                    print(
                        "#####################  malicious client MALICIOUS KEY SENT #################")
                    print(dict_obj["uniqueId"])
                    result = {'message': "BAD KEY SENT", 'received': True,
                              'model_response': buff.read(), 'unique_id': dict_obj["uniqueId"]}
        else:
            print(
                "#####################  malicious client NO UNIQUE_ID KEY FOUND#################")
            print(dict_obj["uniqueId"])
            result = {'message': "UNIQUE_ID NOT FOUND", 'received': True,
                      'model_response': buff.read(), 'unique_id': dict_obj["uniqueId"]}

        print("sending response -->")

        print(f"Train Acc Dict: {train_acc_dict}")
        print(f"Test Acc Dict: {test_acc_dict}")
        print(f"Train Loss Dict: {train_loss_dict}")
        print(f"Test Loss Dict: {test_loss_dict}")

        acc_metric_all = 0
        num_acc_metrics_all = len(test_acc_dict)
        for i in range(len(test_acc_dict)):
            if(len(test_acc_dict[i])-1 >= 0):
                acc_metric_all += test_acc_dict[i][len(test_acc_dict[i])-1]
            else:
                num_acc_metrics_all -= 1
        acc_metric_all /= num_acc_metrics_all
        acc_metrics_for_macawed.append(acc_metric_all)

        print("NUM_METRICS_ALL:", num_acc_metrics_all)
        print("MACAWED ACC METRIC:", acc_metric_all)
        
        with open('acc_metrics_output.txt', 'w') as f:
            f.write(f"NUM_METRICS_ALL: {num_acc_metrics_all}\n")
            f.write(f"MACAWED ACC METRICS: {acc_metrics_for_macawed}\n")

        create_plot("Accuracy", "Train")
        create_plot("Loss", "Train")
        create_plot("Accuracy", "Test")
        create_plot("Loss", "Test")

        print("------------------------------------------------------------")
        print(
            f"------ Fed Server: Federation process Completed for {message} ------")
        print("------------------------------------------------------------")
        return pb2.FedMessageResponse(**result)

def generate_save_plot(avg_values, label):
    x_values = range(1, len(avg_values) + 1)
    plt.plot(x_values, avg_values, marker='o', linestyle="-", color='b', label=label)

def create_plot(type_of_graph, type):
    """Create the training and accuracy plots"""
    plt.switch_backend('Agg')
    plt.figure(figsize=(10, 6))
    
    if type == "Train":
        if type_of_graph == "Accuracy":
            client_values = [values for CLIENT_ID, values in train_acc_dict.items() if CLIENT_ID not in MALICIOUS_CLIENTS]
        elif type_of_graph == "Loss":
            client_values = [values for CLIENT_ID, values in train_loss_dict.items() if CLIENT_ID not in MALICIOUS_CLIENTS]
        else:
            print("Asked to plot invalid graph type")
            return
    elif type == "Test":
        if type_of_graph == "Accuracy":
            client_values = [values for CLIENT_ID, values in test_acc_dict.items() if CLIENT_ID not in MALICIOUS_CLIENTS]
        elif type_of_graph == "Loss":
            client_values = [values for CLIENT_ID, values in test_loss_dict.items() if CLIENT_ID not in MALICIOUS_CLIENTS]
        else:
            print("Asked to plot invalid graph type")
            return
    else:
        print("Invalid dataset type")
        return
    # Ensure all lists are of the same length by padding shorter ones with NaN
    if client_values:
        max_length = max(len(values) for values in client_values)  # Find longest sequence

        # Pad shorter sequences with NaN to match max_length
        client_values_padded = [np.pad(values, (0, max_length - len(values)), constant_values=np.nan) for values in client_values]

        # Convert to NumPy array and compute mean while ignoring NaNs
        client_values_array = np.vstack(client_values_padded)
        avg_values = np.nanmean(client_values_array, axis=0)  # Ignore NaNs in mean calculation

        # Plot the average
        generate_save_plot(avg_values, label=f"Average {type_of_graph}")
    
    # plt.title(f'Model {type} {type_of_graph} Over Time ({no_of_clients} clients, {int(len(MALICIOUS_CLIENTS) / no_of_clients * 100)}% malicious)')
    plt.title(f'Model (w/ MACAWED) {type} {type_of_graph} Over Time ({no_of_clients} clients, 20% malicious)')
    plt.xlabel("Epoch")
    plt.ylabel(type_of_graph)
    plt.grid(True)
    
    folder_path = './plots_fed_server'
    os.makedirs(folder_path, exist_ok=True)
    file_path = os.path.join(folder_path, f'{type}_{type_of_graph}_plot.png')
    plt.savefig(file_path)


def serve(server_ip, port):
    """
    google grpc booiler plate code the launch a server
    """
    print(f"FED SERVER Running on IP: {server_ip} -  port: {port}")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    pb2_grpc.add_UnaryServicer_to_server(FedUnaryService(), server)
    server.add_insecure_port(f'{server_ip}:{port}')
    server.start()
    server.wait_for_termination()


if __name__ == '__main__':
    """ Main method to kick start Fed server"""

    #  Read the config file which contains all the wiring to run this project e.g. which port  to launch clients, server etc
    absolute_path = os.path.dirname(__file__)
    config_file = open("init_config.json", 'r')
    config_json = json.load(config_file)
    config_file.close()
    config_file = open("config.json", 'w')
    json.dump(config_json, config_file, indent=4)
    config_file.close()
    config_file = open("config.json", 'r')
    FED_SERVER_IP = config_json["FED_SERVER_IP"]
    FED_SERVER_PORT = config_json["FED_SERVER_PORT"]
    no_of_clients = len(config_json["CLIENTS_AND_PORTS"].keys())
    MALICIOUS_CLIENTS = config_json["MALICIOUS_CLIENTS"]
    
    train_acc_dict = {}
    train_loss_dict = {}
    test_acc_dict = {}
    test_loss_dict = {}

    for i in range(no_of_clients):
        train_acc_dict[i] = []
        train_loss_dict[i] = []
        test_acc_dict[i] = []
        test_loss_dict[i] = []
    # print(acc_loss_dict)

    serve(FED_SERVER_IP, FED_SERVER_PORT)
