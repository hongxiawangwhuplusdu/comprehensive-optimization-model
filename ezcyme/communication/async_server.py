import socket
import select
import logging
import threading
import json

try:
    from .supported_communication_data import SUPPORTED_COMMUNICATION_DATA
except ImportError:
    from supported_communication_data import SUPPORTED_COMMUNICATION_DATA

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class Server:
    def __init__(self, getter_func, setter_func, port=12345):
        host = socket.gethostbyname(socket.gethostname())
        self.host = host
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.bind((self.host, self.port))
        self.socket.listen(1)
        self.data_queue_size = 50
        self.data_queue = []
        self.connection = None
        self.address = None
        self.running = True
        logger.info(f"Server is listening on {self.host}:{self.port}")

        client_handler = threading.Thread(target=self.handle_to_client, args=(getter_func, setter_func,))
        client_handler.daemon = True  # Allow thread to exit when main program exits
        client_handler.start()

    def accept(self):
        return self.socket.accept()

    def handle_to_client(self, getter_func, setter_func):
        while self.running:
            if self.connection is None:
                self.connection, self.address = self.accept()
                logger.info(f"Connection from {self.address} has been established.")

            read_sockets, _, error_sockets = select.select([self.connection], [], [self.connection], 5)
            if self.connection in error_sockets:
                logger.info(f"Connection from {self.address} has been closed.")
                self.connection = None
            if self.connection in read_sockets:
                try:
                    self.response(getter_func, setter_func)
                except ConnectionResetError:
                    logger.info(f"Connection from {self.address} has been closed.")
                    self.connection = None

    def receive(self, size=1024):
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

    def response(self, getter_func, setter_func):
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
                data['value'] = getter_func(received)
                self.send(data)
                return True
            elif request_type.lower() == 'post':
                setter_func(received)
                return True
        elif msg_type.lower() == 'response':
            logger.info(f"Received data from client: {received}")
            return True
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
            logger.warning("Params must be a dictionary")
            return False
        if not all(each in params.keys() for each in ['data_name']):
            logger.warning("Params must be a dictionary with keys 'data_name'")
            return False
        if params.get('data_name', None) not in SUPPORTED_COMMUNICATION_DATA['client']:
            logger.warning(f"Data Name {params.get('data_name', None)} is not supported for client to server communication")
            return False
        return True

    def close(self):
        self.running = False
        if self.connection:
            self.connection.close()
        self.socket.close()

def start_server(getter_func, setter_func):
    server_thread = threading.Thread(target=Server, args=(getter_func, setter_func))
    server_thread.daemon = True
    server_thread.start()
    return server_thread, server_thread

def stop_server(server, server_thread):
    server.close()
    server_thread.join()
