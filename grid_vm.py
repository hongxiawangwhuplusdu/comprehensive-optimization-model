import logging
import pika
from event_bus import EventBus
from simulation_config_for_du import *

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

BESS_NODE_DEVICE_ID_MAPPINGS = {
    '251': {
        PH_A_LABEL: 'BESS_251A',
        PH_B_LABEL: 'BESS_251B',
        PH_C_LABEL: 'BESS_251C'
    },
    '66': {
        PH_A_LABEL: 'BESS_66A',
        PH_B_LABEL: 'BESS_66B',
        PH_C_LABEL: 'BESS_66C'
    },
    '450-451': {
        PH_A_LABEL: 'BESS_450-451A',
        PH_B_LABEL: 'BESS_450-451B',
        PH_C_LABEL: 'BESS_450-451C'
    }
}

BESS_DEVICE_ID_NODE_MAPPINGS = {
    'BESS_251A': ('251', 'a'),
    'BESS_251B': ('251', 'b'),
    'BESS_251C': ('251', 'c'),
    'BESS_66A': ('66', 'a'),
    'BESS_66B': ('66', 'b'),
    'BESS_66C': ('66', 'c'),
    'BESS_450-451A': ('450-451', 'a'),
    'BESS_450-451B': ('450-451', 'b'),
    'BESS_450-451C': ('450-451', 'c'),
}


class GridVM:
    def __init__(self, control_center_ip, grid_vm_ip='localhost', grid_vm_id=GRID_VM_ID,
                 control_center_vm_id=CONTROL_CENTER_VM_ID):
        self.publish_bus = EventBus(host=grid_vm_ip, vm_id=grid_vm_id)
        self.subscribe_bus = EventBus(host=control_center_ip, vm_id=control_center_vm_id)
        self.current_hour = 0

    def handle_opf_dispatch_event(self, ch, method, properties, body):
        message = eval(body)
        print("OPF Dispatch received:")
        print(message)

        print("Current hour: ", self.current_hour)

        self.current_hour += 1

    def publish_soc(self):
        soc = {
            DATA_ID: {
                "BESS_251A": 0.5,
                "BESS_251B": 0.5,
                "BESS_251C": 0.5,
                "BESS_66A": 0.5,
                "BESS_66B": 0.5,
                "BESS_66C": 0.5,
                "BESS_450-451A": 0.5,
                "BESS_450-451B": 0.5,
                "BESS_450-451C": 0.5
            }
        }
        self.publish_bus.publish_event(BESS_SOCS_ID, soc)
        print("SOC Published.")


if __name__ == "__main__":
    control_center_ip = "10.130.180.229"
    grid_vm_ip = "10.130.180.228"

    grid_vm = GridVM(control_center_ip, grid_vm_ip)
    grid_vm.subscribe_bus.subscribe_event(PV_SETPOINTS_ID, grid_vm.handle_opf_dispatch_event)
    grid_vm.subscribe_bus.subscribe_event(BESS_SETPOINTS_ID, grid_vm.handle_opf_dispatch_event)
    grid_vm.subscribe_bus.subscribe_event(READY_TO_DISPATCH_ID, grid_vm.handle_opf_dispatch_event)
    grid_vm.publish_soc()
    grid_vm.subscribe_bus.start_consuming()
