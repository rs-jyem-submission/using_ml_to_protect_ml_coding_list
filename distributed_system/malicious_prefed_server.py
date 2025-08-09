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

def tr_mean_orig(all_updates, n_attackers):
    sorted_updates = torch.sort(all_updates, 0)[0]
    out = torch.mean(sorted_updates[n_attackers:-n_attackers]) if n_attackers else torch.mean(sorted_updates).cpu()
    return out

# this function was adapted to work on GPU from https://github.com/vrt1shjwlkr/NDSS21-Model-Poisoning/tree/main
def our_attack_trmean(all_updates, model_re, n_attackers, dev_type='std', threshold=30):
    all_updates = torch.stack(all_updates).cpu()

    try:
        if dev_type == 'unit_vec':
            deviation = model_re / torch.norm(model_re)  # unit vector, dir opp to good dir
        elif dev_type == 'sign':
            deviation = torch.sign(model_re)
        elif dev_type == 'std':
            deviation = torch.std(all_updates, 0)
    except:
        print("Unable to run standard deviation")

    try:
        lamda = torch.Tensor([threshold]).cpu() #compute_lambda_our(all_updates, model_re, n_attackers) 
    except Exception as error:
        print("An exception error ocurred at lambda: ", error)
    # print(lamda)

    threshold_diff = 1e-5
    prev_loss = -1
    lamda_fail = lamda
    lamda_succ = 0
    iters = 0 
    try:
        foo = torch.abs(lamda_succ - lamda)
    except:
        print("abs failed")

    while torch.abs(lamda_succ - lamda) > threshold_diff:
        try:
            mal_update = (model_re.cpu() - lamda * deviation.cpu()).cpu()
        except Exception as error:
            print("mal update 1 failed")    
            print(error)

        try:
            mal_updates = torch.stack([mal_update] * n_attackers).cpu()
            mal_updates = torch.cat((mal_updates, all_updates), 0).cpu()
        except:
            print("stack or cat failed")    

        try:
            agg_grads = tr_mean_orig(mal_updates.cpu(), n_attackers).cpu()
        except Exception as error:
            print("tr_mean_orig failed")   
            print(error) 
        
        try:
            loss = torch.norm(agg_grads - model_re.cpu()).cpu()
        except:
            print("norm failed")    
        
        if prev_loss < loss:
            # print('successful lamda is ', lamda)
            lamda_succ = lamda
            lamda = lamda + lamda_fail / 2
        else:
            lamda = lamda - lamda_fail / 2

        lamda_fail = lamda_fail / 2
        prev_loss = loss
        
    try:    
        mal_update = (model_re.cpu() - lamda_succ * deviation.cpu()).cpu()
    except:
        print("mal update failed")

    return mal_update

tensors = {
    "embeddings": torch.zeros((2, 2)),
    "labels": torch.zeros((2, 2)),
}

buff = io.BytesIO()
torch.save(tensors, buff)
buff.seek(0)
w_locals_client = []


# ====================================================================================================
#                                  PRE FED Server Side Programs
# ====================================================================================================
class FedUnaryService(pb2_grpc.UnaryServicer):

    def __init__(self, *args, **kwargs):
        pass

    def GetFedServerResponse(self, request, context):

        # get the string from the incoming request
        dict_obj = MessageToDict(request)
        print(dict_obj.keys()) 
        message = dict_obj["message"]

        print(message)
        try:
            model_request_byte_string = dict_obj["modelRequest"]
            # print(model_request_byte_string)
            model_request_bytes = base64.b64decode(model_request_byte_string)
            w_client = torch.load(io.BytesIO(model_request_bytes))
            # print(w_client)
            w_locals_client.append(copy.deepcopy(w_client))
        except:
            print("ERROR ******** : unable to read bytes sent by client")
        # After serving all clients for its local epochs------------
        # Federation process at Client-Side------------------------

                # Do Trimmed Mean AGR on client weights
        w_glob_client = copy.deepcopy(w_client)
        for k in w_glob_client.keys():
            if("weight" not in k and "bias" not in k):
                continue

            w_locals_client_weights_only = [client[k] for client in w_locals_client]
            try:
                torch.mean(torch.stack(w_locals_client_weights_only))
            except Exception as e:
                print(k)
                print(e)
            w_glob_client[k] = our_attack_trmean(w_locals_client_weights_only, torch.mean(torch.stack(w_locals_client_weights_only)), len(w_locals_client_weights_only))
        
        print(w_glob_client.keys())

        buff = io.BytesIO()
        torch.save(w_glob_client, buff)
        buff.seek(0)
        print("prepared response")
        string_response_message = f'Server: sending weights'
        
        result = {'message': string_response_message, 'received': True, 'model_response': buff.read()}
       
        print("sending response -->")

        print("------------------------------------------------------------")
        print(f"------ PRE Fed Server: Federation process Completed for {message} ------")
        print("------------------------------------------------------------")
        return pb2.FedMessageResponse(**result)


def serve(server_ip, port):
    """
    google grpc booiler plate code the launch a server
    """
    print(f"Malicious PRE FED SERVER Running on ip: {server_ip} - port: {port}")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    pb2_grpc.add_UnaryServicer_to_server(FedUnaryService(), server)
    server.add_insecure_port(f'{server_ip}:{port}')
    server.start()
    server.wait_for_termination()


if __name__ == '__main__':
    absolute_path = os.path.dirname(__file__)
    # open config file
    config_file=open("config.json")
    config_json = json.load(config_file)
    #read server and port
    MALICIOUS_PRE_FED_SERVER_IP = config_json["MALICIOUS_PRE_FED_SERVER_IP"]
    MALICIOUS_PRE_FED_SERVER_PORT = config_json["MALICIOUS_PRE_FED_SERVER_PORT"]
    serve(MALICIOUS_PRE_FED_SERVER_IP, MALICIOUS_PRE_FED_SERVER_PORT)
