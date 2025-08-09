import grpc
import unary_pb2_grpc as pb2_grpc
import unary_pb2 as pb2
import torch
import io
from google.protobuf.json_format import MessageToDict
import base64


class UnaryClient(object):
    """
    Client for gRPC functionality
    """

    def __init__(self):
        self.host = 'localhost'
        self.server_port = 50051

        # instantiate a channel
        self.channel = grpc.insecure_channel(
            '{}:{}'.format(self.host, self.server_port))

        # bind the client and the server
        self.stub = pb2_grpc.UnaryStub(self.channel)

    def get_url(self, message):
        """
        Client function to call the rpc for GetServerResponse
        """
        message = pb2.Message(message=message)
        print(f'{message}')
        return self.stub.GetServerResponse(message)


if __name__ == '__main__':
    client = UnaryClient()
    result = client.get_url(message="Client: Hello Server you there?")
    print("#########################")
    # print(f'{result}')
    dict_obj = MessageToDict(result)
    # print(dict_obj)
    model_response_byte_string = dict_obj["modelResponse"]
    print(type(model_response_byte_string))
    model_response_bytes = base64.b64decode(model_response_byte_string)
    print(type(model_response_bytes))
    print(model_response_bytes)
    # Assuming 'tensor_bytes' contains the byte representation of the tensor
    tensor = torch.load(io.BytesIO(model_response_bytes))
    print(tensor)
