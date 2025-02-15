# Description: This file contains the EventBus class which is used to interact with the RabbitMQ event bus.
import pika

# ----------------------------------------------------------------------------------------------------------------------
# --------------------------------------------EVENT BUS CLASS-----------------------------------------------------------
# ----------------------------------------------------------------------------------------------------------------------
class EventBus:
    def __init__(self, host='localhost', vm_id=None):
        self.connection = pika.BlockingConnection(pika.ConnectionParameters(host, heartbeat=0))
        self.channel = self.connection.channel()
        self.vm_id = vm_id

    def declare_queue(self, event_type):
        queue_name = f"{event_type}.{self.vm_id}"
        self.channel.queue_declare(queue=queue_name)
        self.channel.queue_purge(queue_name)
        return queue_name

    def publish_event(self, event_type, message):
        routing_key = f"{event_type}.{self.vm_id}"
        self.channel.basic_publish(exchange='', routing_key=routing_key, body=str(message))
        print(f"Published {event_type} event to {routing_key}")

    def subscribe_event(self, event_type, callback):
        queue_name = self.declare_queue(event_type)
        self.channel.basic_consume(queue=queue_name, on_message_callback=callback, auto_ack=True)
        print(f"Subscribed to {event_type} events on {queue_name}")

    def start_consuming(self):
        print("Starting to consume messages...")
        self.channel.start_consuming()

