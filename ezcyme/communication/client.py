import socket
import logging
import threading
import json
try:
    from .supported_communication_data import SUPPORTED_COMMUNICATION_DATA
except:
    from supported_communication_data import SUPPORTED_COMMUNICATION_DATA

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class Client:
    def __init__(self, getter_func, host, port=12345, embedded=False):
        self.getter_func = getter_func
        self.embedded = embedded
        self.host = host
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.connect((self.host, self.port))
        logger.info(f"Connected to {self.host}:{self.port}")
        self.connection = None
        self.data_queue_size = 50
        self.data_queue = []

        if not self.embedded:
            server_handler = threading.Thread(target=self.handle_from_server)
            server_handler.start()
        # else:
        #     self.socket.settimeout(10)
        #     self.handle_from_server()

    def _handle_from_server(self):
        try:
            return self.response()
        except ConnectionResetError:
            logger.info(f"Connection to {self.host}:{self.port} has been closed.")
            self.connection = None
            return False

    def handle_from_server(self):
        if not self.embedded:
            while True:
                self._handle_from_server()
        else:
            return self._handle_from_server()

    def receive(self, size=1024):
        received = self.socket.recv(size)
        received = json.loads(received.decode())
        if len(self.data_queue) >= self.data_queue_size:
            self.data_queue.pop(0)
        self.data_queue.append(received)
        return received

    def send(self, data):
        data = json.dumps(data)
        self.socket.sendall(data.encode())
        return True

    def response(self):
        self.socket.settimeout(10)
        received = self.receive()
        msg_type = received.get('msg_type', None)
        if msg_type.lower() == 'request':
            request_type = received.get('request_type', None)
            if request_type.lower() == 'get':
                data = {}
                received.pop('msg_type', None)
                received.pop('request_type', None)
                data.update(received)
                data['msg_type'] = 'response'
                data['value'] = self.getter_func(received)
                self.send(data)
                return True
        elif msg_type.lower() == 'response':
            # print(f"Received data from server: {received}")
            return received
        return False

    def request(self, params):
        params['msg_type'] = params.get('msg_type', 'request')
        params['request_type'] = params.get('request_type', 'get')
        if params['request_type'].lower() == 'get':
            if not self.validate_get_request_for_server(params):
                return False
        elif params['request_type'].lower() == 'post':
            if not self.validate_post_request_for_server(params):
                return False
        self.send(params)
        return True

    @staticmethod
    def validate_get_request_for_server(params):
        if not isinstance(params, dict):
            logger.warning(f"Response must be a dictionary")
            return False
        if not all(each in params.keys() for each in ['data_name', 'device_number']):
            logger.warning("Response must be a dictionary with keys 'data_name', 'device_number'")
            return False
        if params.get('data_name', None) not in SUPPORTED_COMMUNICATION_DATA['server']:
            logger.warning(
                f"Data Name {params.get('data_name', None)} is not supported for server to client communication")
            return False
        return True

    @staticmethod
    def validate_post_request_for_server(data):
        if not isinstance(data, dict):
            logger.warning(f"Response must be a dictionary")
            return False
        if not all(each in data.keys() for each in ['data_name', 'device_number', 'value']):
            logger.warning("Response must be a dictionary with keys 'data_name', 'device_number', 'value'")
            return False
        if data.get('data_name', None) not in SUPPORTED_COMMUNICATION_DATA['server']:
            logger.warning(
                f"Data Name {data.get('data_name', None)} is not supported for server to client communication")
            return False
        return True

    def close(self):
        self.socket.close()


if __name__ == "__main__":
    client = Client("localhost")