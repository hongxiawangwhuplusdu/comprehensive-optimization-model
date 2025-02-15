import socket
import select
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


class Server:
    def __init__(self, getter_func, setter_func, port=12345, embedded=False):
        self.embedded = embedded
        self.getter_func = getter_func
        self.setter_func = setter_func
        host = socket.gethostbyname(socket.gethostname())
        self.host = host
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        while True:
            try:
                self.socket.bind((self.host, self.port))
                break
            except:
                self.port += 1
        self.socket.listen(1)
        self.data_queue_size = 50
        self.data_queue = []
        self.connection = None
        logger.info(f"Server is listening on {self.host}:{self.port}")

        if not self.embedded:
            client_handler = threading.Thread(target=self.handle_from_client)
            client_handler.start()
        else:
            # wait for connection and is blocking
            self.socket.settimeout(60)
            self.handle_from_client()
    def accept(self):
        return self.socket.accept()

    def _handle_from_client(self):
        if self.connection is None:
            # print('Waiting for connection...')
            self.connection, self.address = self.accept()
            logger.info(f"Connection from {self.address} has been established.")

        read_sockets, _, error_sockets = select.select([self.connection], [], [self.connection], 5)
        if self.connection in error_sockets:
            logger.info(f"Connection from {self.address} has been closed.")
            self.connection = None
        if self.connection in read_sockets:
            try:
                self.response()
            except ConnectionResetError:
                logger.info(f"Connection from {self.address} has been closed.")
                self.connection = None

    def handle_from_client(self):
        if not self.embedded:
            while True:
                self._handle_from_client()
        else:
            self._handle_from_client()

    def receive(self, size=1024):
        self.connection.settimeout(10)
        received = self.connection.recv(size)
        received = json.loads(received.decode())
        if len(self.data_queue) >= self.data_queue_size:
            self.data_queue.pop(0)
            self.data_queue.append(received)
        return received

    def send(self, data):
        data = json.dumps(data)
        self.connection.sendall(data.encode())
        return True

    def response(self):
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
            elif request_type.lower() == 'post':
                self.setter_func(received)
                return True
        elif msg_type.lower() == 'response':
            # print(f"Received data from client: {received}")
            return received
        return False

    def request(self, params):
        params['msg_type'] = params.get('msg_type', 'request')
        params['request_type'] = params.get('request_type', 'get')
        if not self.validate_get_request_for_client(params):
            return False
        self.send(params)
        return True

    @staticmethod
    def validate_get_request_for_client(params):
        if not isinstance(params, dict):
            logger.warning(f"Params must be a dictionary")
            return False
        if not all(each in params.keys() for each in ['data_name']):
            logger.warning("Params must be a dictionary with keys 'data_name'")
            return False
        if params.get('data_name', None) not in SUPPORTED_COMMUNICATION_DATA['client']:
            logger.warning(f"Data Name {params.get('data_name', None)} is not supported for client to server communication")
            return False
        return True

    def close(self):
        self.connection.close()


if __name__ == "__main__":
    server = Server()