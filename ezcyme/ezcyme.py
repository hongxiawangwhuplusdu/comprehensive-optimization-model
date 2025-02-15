import logging
import os
import sys
import pandas as pd
import inspect
from typing import List, Dict, Union
try:
    from .utils import add_cympy_path, parse_getter_setter_paths, _property_path_cache, import_submodules
except:
    from utils import add_cympy_path, parse_getter_setter_paths, _property_path_cache, import_submodules

try:
    from .communication.server import Server
    from .communication.client import Client
except:
    from communication.server import Server
    from communication.client import Client

logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

try:
    add_cympy_path()
    import cympy # type: ignore
except ImportError as e:
    logger.warning("Cympy is not found in the default folder. Please set the corresponding envrionment variable."
          "For example, CYMPY_PATH = \\path_to_cyme_installation\\cyme")
    raise e

DEVICE_TYPE_NUM_TO_ENUM = {v:k
    for k,v in cympy.enums.DeviceType.__dict__.items()}
EQUIPMENT_TYPE_NUM_TO_ENUM = {v:k
    for k,v in cympy.enums.EquipmentType.__dict__.items()}

def get_class_properties(cls):
    return [name for name, value in inspect.getmembers(cls, lambda v: isinstance(v, property))]

from cympy.properties.abstractClass import _DevicesChoices # type: ignore
from cympy.properties import * # type: ignore
from cympy.properties.CymeEnums import * # type: ignore
DEVICES_CHOICES = get_class_properties(_DevicesChoices)
DEVICE_TYPE_PROPERTIES = {}
for device_choice in DEVICES_CHOICES:
    device_cls = getattr(cympy.properties, device_choice, None)
    if device_cls:
        DEVICE_TYPE_PROPERTIES[device_choice] = get_class_properties(device_cls)


        def obj_to_dict(obj):
            if isinstance(obj, (_properties._STR_LIST, _properties._ENUM_LIST, _properties._CYME_LIST)):
                values = []
                for value in obj.GetValues():
                    values.append(obj_to_dict(value))
                return values
            elif isinstance(obj, type):
                # Handling class-level attributes
                if obj in _CymeEnums.__dict__.values() or obj in _abstractClass.__dict__.values() or obj in _properties.__dict__.values():
                    return {attr: getattr(obj, attr) for attr in dir(obj) if
                            not callable(getattr(obj, attr)) and not attr.startswith('_')}
            elif getattr(obj, '__module__', None) == _abstractClass.__name__:  # Handle _abstractClass instance
                return {attr: getattr(obj, attr) for attr in dir(obj) if
                        not callable(getattr(obj, attr)) and not attr.startswith('_')}
            elif hasattr(obj, "__dict__"):
                return obj_to_dict(obj)
            else:
                return obj


def to_dict(obj):
    if isinstance(obj, (cympy.properties.CymeEnums._Enum, )) or not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key, val in obj.__dict__.items():
        if key.startswith("_"):
            continue
        element = []
        if isinstance(val, list):
            for item in val:
                element.append(to_dict(item))
        else:
            element = to_dict(val)
        result[key] = element
    return result

import cympy.properties.CymeEnums as _CymeEnums # type: ignore
import cympy.properties.abstractClass as _abstractClass # type: ignore
import cympy.properties.properties as _properties # type: ignore

class EzCyme:
    """
    Easy CYME class to interact with CYME using Cympy
    """
    def __init__(self, study_path=None):
        self.embedded = os.path.basename(sys.executable).lower() == 'cyme.exe'
        if self.embedded:
            logger.info("Running ezcyme in embedded mode.")
        # dynamically import all cympy modules to cympy object
        import_submodules('cympy')
        self.cympy = cympy

        self.study_path = study_path
        self._devices = []
        self._keywords = []
        self._device_related_keywords = {}
        self.load_flow_initialized = False

        if study_path and not self.embedded:
            self.open_study(study_path)

        self.server = None
        self.client = None

    def open_study(self, study_path: str) -> cympy.study:
        """
        Open a CYME study
        :param study_path: str path to the study file
        :return: cympy.study
        """
        try:
            cympy.study.Open(study_path)
            logger.info(f"Study {os.path.basename(study_path)} is opened successfully.")
        except cympy.err.CymError as e:
            logger.warning(e)
        return True

    def close_study(self):
        """
        Close the current study
        """
        cympy.study.Close()
        self.study_path = None
        return True

    def save_study(self, study_path: str):
        """
        Save the current study
        :param study_path: str path to the study file
        """
        cympy.study.Save(os.path.abspath(study_path))
        return True

    def check_and_initialize_load_flow(self):
        if not self.load_flow_initialized:
            logger.warning("Load flow is not initialized.")
            logger.info("Initializing load flow.")
            self.load_flow()
        return True

    def get_device(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices) -> cympy.dm.Device:
        """
        Get device information
        :param device_number: Union[str, int] device number
        :param device_type: (Optional) cympy.enums.DeviceType, NOTE!: if is default, it only gets the first device with the same device number
        :return: dict of device information
        """
        device_number = str(device_number)
        device = self.cympy.study.GetDevice(device_number, device_type)

        device_number = device.DeviceNumber
        device_type = device.DeviceType
        device_type_enum = DEVICE_TYPE_NUM_TO_ENUM[device.DeviceType]
        equipment_id = device.EquipmentID
        equipment_type = device.EquipmentType
        equipment_type_enum = EQUIPMENT_TYPE_NUM_TO_ENUM[device.EquipmentType]
        location = device.Location
        network_id = device.NetworkID
        section_id = device.SectionID

        sanitized_device = {
            "device_number": device_number,
            "device_type_enum": device_type_enum,
            "equipment_id": equipment_id,
            "equipment_type_enum": equipment_type_enum,
            "location": location,
            "network_id": network_id,
            "section_id": section_id,
            "device_type_id": device_type,
            "equipment_type_id": equipment_type,
            "internal_device": device,
        }

        return sanitized_device

    @staticmethod
    def flatten_list_to_dict(li):
        flattened_dict = {}
        for item in li:
            if isinstance(item, list):
                flattened_dict.update(EzCyme.flatten_list_to_dict(item))
            elif isinstance(item, dict):
                flattened_dict = {**flattened_dict, **item}
        return flattened_dict

    @staticmethod
    def obj_to_dict(obj):
        if isinstance(obj, _properties._READ_ONLY_MEMBERS):
            constructor = obj.__class__
            tmp_constructor_properties = [name for name, value in
                                          inspect.getmembers(constructor, lambda v: isinstance(v, property))]
            # skip InitFromEquipFlags property as there is an internal bug in cympy
            tmp_constructor_properties = [property_id for property_id in tmp_constructor_properties if
                                          property_id != 'InitFromEquipFlags']
            constructor_properties = {}
            property_paths = _property_path_cache.get(constructor.__name__, {})
            if not property_paths:
                property_paths = parse_getter_setter_paths(constructor)
                _property_path_cache[constructor.__name__] = property_paths
            for property_id in tmp_constructor_properties:
                # _getter_path, _setter_path = get_dynamic_constructed_getter_path(obj, property_id), get_dynamic_constructed_setter_path(obj, property_id)
                path = property_paths.get(property_id, {'getter_path': '', 'setter_path': ''})
                path['getter_path'] = path['getter_path'].replace('self._path', 'obj._path')
                try:
                    path['getter_path'] = eval(path['getter_path'])
                except:
                    pass
                path['setter_path'] = path['setter_path'].replace('self._path', 'obj._path')
                try:
                    path['setter_path'] = eval(path['setter_path'])
                except:
                    pass
                try:
                    constructor_properties[(path['getter_path'], path['setter_path'])] = getattr(obj, property_id)
                except:
                    constructor_properties[(path['getter_path'], path['setter_path'])] = None
                # except cympy.err.CymError as e:
                #     # print(e)
                #     pass
            instance_members = {name: val for name, val in obj.__dict__.items() if not name.startswith('_')}
            instance_members = {name: val for name, val in instance_members.items() if
                                name not in constructor_properties}
            instance_members = [EzCyme.obj_to_dict(val) for name, val in instance_members.items()]

            flattened_instance_members = EzCyme.flatten_list_to_dict(instance_members)

            return {**constructor_properties, **flattened_instance_members}
            # return {**constructor_properties, **instance_members}
            # return {'property': constructor_properties, 'member': instance_members}

        elif isinstance(obj, (_properties._STR_LIST, _properties._ENUM_LIST, _properties._CYME_LIST)):
            values = []
            try:
                for value in obj.GetValues():
                    values.append(EzCyme.obj_to_dict(value))
            except cympy.err.CymError as e:  # there is a internal bug in cympy
                # print(e)
                pass
            return values
        elif isinstance(obj, type):
            # Handling class-level attributes
            if obj in _CymeEnums.__dict__.values() or obj in _abstractClass.__dict__.values() or obj in _properties.__dict__.values():
                return {attr: getattr(obj, attr) for attr in dir(obj) if
                        not callable(getattr(obj, attr)) and not attr.startswith('_')}
        elif getattr(obj, '__module__', None) == _abstractClass.__name__:  # Handle _abstractClass instance
            return {attr: getattr(obj, attr) for attr in dir(obj) if
                    not callable(getattr(obj, attr)) and not attr.startswith('_')}
        elif hasattr(obj, "__dict__"):
            return EzCyme.obj_to_dict(obj)
        else:
            return obj

    def get_device_properties(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices, only_property=True) -> Dict:
        """
        Get device properties
        :param device_number: Union[str, int] device number
        :param device_type: (Optional) cympy.enums.DeviceType
        :return: Dict of device properties
        """
        device_number = str(device_number)
        device = self.get_device(device_number, device_type)
        _device = device['internal_device']

        property_constructor = getattr(cympy.properties, device['device_type_enum'], None)
        property_instance = property_constructor(device_number, _device)

        flattened_dict = self.obj_to_dict(property_instance)
        if only_property:
            ret = {}
            for key, val in flattened_dict.items():
                if isinstance(key, tuple) and len(key) == 2:
                    ret[key] = val
            flattened_dict = ret
        return flattened_dict

        # property_constructor = getattr(cympy.properties, device['device_type_enum'], None)
        # if property_constructor:
        #     property_instance = property_constructor(device_number, _device)
        #
        #     constructor_properties = [name for name, value in inspect.getmembers(property_constructor, lambda v: isinstance(v, property))]
        #     constructor_properties = {property_id: getattr(property_instance, property_id) for property_id in constructor_properties}
        #
        #     instance_members = {name:val for name, val in property_instance.__dict__.items() if not name.startswith('_')}
        #     instance_members = {name:val for name, val in instance_members.items() if name not in constructor_properties}
        #     instance_members = {name:obj_to_dict(val) for name, val in instance_members.items()}
        #
        #     device_members_others = {name:val for name, val in device_members.items() if name not in device_members_is_enum}
        #     device_members_is_list = {name:val for name, val in device_members_others.items()if isinstance(val, (cympy.properties.properties._STR_LIST, cympy.properties.properties._ENUM_LIST, cympy.properties.properties._CYME_LIST))}
        #     device_members_is_list = {name: list(val.GetValues()) for name, val in device_members_is_list.items()}
        #     device_members_others = {name:val for name, val in device_members_others.items() if name not in device_members_is_list}
        #     device_members_is_abstract = {name:val for name, val in device_members_others.items() if getattr(device_members_others['ExtensionsChoices'], '__module__', None) == cympy.properties.abstractClass.__name__}
        #     device_members_others = {name:val for name, val in device_members_others.items() if name not in device_members_is_abstract}
        #     device_members_others = {property: _device.GetValue(property) for property in device_members_others}
        #     device_members_not_enum = {**device_members_others, **device_members_is_list, **device_members_is_abstract}
        #
        #     # recursivly get the attributes of the
        #
        # else:
        #     device_members_is_enum = {}
        #     device_members_not_enum = {}
        # device_properties = {
        #     'cls_properties': device_cls_properties,
        #     'instance_properties_not_enum': device_members_not_enum,
        #     'instance_properties_is_enum': device_members_is_enum}
        # return device_properties

    def get_device_property(self, property_id: str, device_number: str, device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices):
        """
        Get device property
        :param property_id: str property id
        :param device_number: str device number
        :param device_type: cympy.enums.DeviceType
        :return: str property value
        """
        return self.cympy.study.GetValueDevice(property_id, device_number, device_type)

    def set_device_property(self, value: Union[str, float, bool], property_id: str, device_number: str, device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices):
        """
        Set device property
        :param value: str|float|bool property value
        :param property_id: str property id
        :param device_number: str device number
        :param device_type: cympy.enums.DeviceType
        """
        pre_value = self.get_device_property(property_id, device_number, device_type)
        self.cympy.study.SetValueDevice(value, property_id, device_number, device_type)
        post_value = self.get_device_property(property_id, device_number, device_type)
        if post_value == pre_value:
            logger.warning(f"Failed to set the property '{property_id}' of device '{device_number}' from '{pre_value}' to '{value}'.")
            return False
        else:
            logger.info(f"Successfully set the property '{property_id}' of device '{device_number}' from '{pre_value}' to '{post_value}'.")
            return True
    def get_device_property_obj(self, device_number: str):
        _device = self.get_device(device_number)['internal_device']
        property_constructor = getattr(cympy.properties, _device.GetObjType(), None)
        if property_constructor:
            property_instance = property_constructor(device_number, _device)
            return property_instance
        return None


    def add_device(self, device_number: str, device_type: cympy.enums.DeviceType, section_id: str) -> cympy.dm.Device:
        """
        Add a device to the study in a section
        :param device_number: str device number
        :param device_type: cympy.enums.DeviceType device type
        :return: cympy.dm.Device
        """
        return self.cympy.study.AddDevice(device_number, device_type, section_id)

    def add_pv(self, device_number: str, section_id: str, location: str = 'To') -> cympy.dm.Device:
        """
        Add a Photovoltaic device to the study in a section
        :param device_number: str device number
        :param section_id: str section id
        :param location: str ['From', 'To'] location, default 'To'
        :return: cympy.dm.Device
        """
        pv = self.add_device(device_number, cympy.enums.DeviceType.Photovoltaic, section_id)
        pv.SetValue(location, 'Location')
        return pv

    def get_devices(self, devices_number: Union[List, None]=None, device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices) -> pd.DataFrame:
        """
        Get all devices in the study
        :param device_type: (Optional) cympy.enums.DeviceType
        :return: DataFrame of devices <device_number, device_type_enum, equipment_id, equipment_type_enum, location, network_id, section_id, device_type_id, equipment_type_id, internal_device>
        """

        if devices_number is None:
            devices = self.cympy.study.ListDevices(device_type)
            devices_number_type = [(device.DeviceNumber, device.DeviceType) for device in devices]

        sanitized_devices = []
        for device_number, device_type in devices_number_type:
            device = self.get_device(device_number, device_type)
            sanitized_devices.append(device)
        return pd.DataFrame(sanitized_devices)

    def get_node(self, node_id: Union[str, int]) -> Dict:
        """
        Get node information
        :param node_id: Union[str, int] node id
        :return: Dict of node information
        """
        node = self.cympy.study.GetNode(node_id)
        node_id = node.ID
        x = node.X
        y = node.Y
        internal_node = node
        return {'node_id': node_id, 'x': x, 'y': y, 'internal_node': internal_node}

    def get_nodes(self, nodes_id: Union[List, None]=None) -> pd.DataFrame:
        """
        Get all nodes in the study
        :param nodes_number: List of node numbers
        :return: DataFrame of nodes <node_number, node_type, node_voltage>
        """
        if nodes_id is None:
            nodes = self.cympy.study.ListNodes()
            nodes_id = [node.ID for node in nodes]

        nodes = []
        for node_number in nodes_id:
            node = self.get_node(node_number)
            nodes.append(node)
        return pd.DataFrame(nodes)

    def get_device_voltage(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices) -> pd.DataFrame:
        """
        Get three phase voltage of a device
        :param device_number: Union[str, int] device number
        :param device_type: (Optional) cympy.enums.DeviceType
        :return: Dict of three phase voltage {'v_a': v_a, 'v_b': v_b, 'v_c': v_c}
        """

        self.check_and_initialize_load_flow()

        device_number = str(device_number)
        v_a = self.cympy.study.QueryInfoDevice('VpuA', device_number, device_type)
        v_b = self.cympy.study.QueryInfoDevice('VpuB', device_number, device_type)
        v_c = self.cympy.study.QueryInfoDevice('VpuC', device_number, device_type)
        v = self.cympy.study.QueryInfoDevice('Vpu', device_number, device_type)

        v_a = self.sanitize_null(v_a)
        v_b = self.sanitize_null(v_b)
        v_c = self.sanitize_null(v_c)
        v = self.sanitize_null(v)
        return {'v': v, 'v_a': v_a, 'v_b': v_b, 'v_c': v_c}

    def get_devices_voltage(self, devices_number: Union[List, None] = None) -> pd.DataFrame:
        """
        Get three phase voltage of multiple devices
        :param devices_number: List of device numbers
        :return: DataFrame of devices with three phase voltage <device_number, v_a, v_b, v_c>
        """
        if devices_number is None:
            devices_number = self.get_devices()['device_number'].tolist()

        voltages = []
        for device_number in devices_number:
            voltage = self.get_device_voltage(device_number)
            voltage['device_number'] = device_number
            voltages.append(voltage)
        df = pd.DataFrame(voltages)
        df = df[['device_number'] + [col for col in df.columns if col != 'device_number']]
        return df

    def get_node_voltage(self, node_id: Union[str, int]) -> Dict:
        """
        Get three phase voltage of a node
        :param node_id: Union[str, int] node id
        :return: Dict of three phase voltage {'v_a': v_a, 'v_b': v_b, 'v_c': v_c}
        """
        self.check_and_initialize_load_flow()
        
        node_id = str(node_id)
        v_a = self.cympy.study.QueryInfoNode('VpuA', node_id)
        v_b = self.cympy.study.QueryInfoNode('VpuB', node_id)
        v_c = self.cympy.study.QueryInfoNode('VpuC', node_id)
        v = self.cympy.study.QueryInfoNode('Vpu', node_id)

        v_a = self.sanitize_null(v_a)
        v_b = self.sanitize_null(v_b)
        v_c = self.sanitize_null(v_c)
        v = self.sanitize_null(v)
        return {'v': v, 'v_a': v_a, 'v_b': v_b, 'v_c': v_c}

    def get_nodes_voltage(self, nodes_id: Union[List, None]=None) -> pd.DataFrame:
        """
        Get three phase voltage of multiple nodes
        :param nodes_id: List of node ids
        :return: DataFrame of nodes with three phase voltage <node_id, v_a, v_b, v_c>
        """
        if nodes_id is None:
            nodes_id = self.get_nodes()['node_id'].tolist()

        voltages = []
        for node_id in nodes_id:
            voltage = self.get_node_voltage(node_id)
            voltage['node_id'] = node_id
            voltages.append(voltage)
        df = pd.DataFrame(voltages)
        df = df[['node_id'] + [col for col in df.columns if col != 'node_id']]
        return df

    def get_device_loading(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices) -> pd.DataFrame:
        """
        Get loading percent of a device
        :param device_number: Union[str, int] device number
        :param device_type: (Optional) cympy.enums.DeviceType
        :return: Dict of overload {'loading_a': loading_a, 'loading_b': loading_b, 'loading_c': loading_c}
        """

        self.check_and_initialize_load_flow()

        device_number = str(device_number)
        loading_a = cympy.study.QueryInfoDevice('LOADINGA', device_number, device_type)
        loading_b = cympy.study.QueryInfoDevice('LOADINGB', device_number, device_type)
        loading_c = cympy.study.QueryInfoDevice('LOADINGC', device_number, device_type)
        loading = cympy.study.QueryInfoDevice('LOADING', device_number, device_type)

        loading_a = self.sanitize_null(loading_a)
        loading_b = self.sanitize_null(loading_b)
        loading_c = self.sanitize_null(loading_c)
        loading = self.sanitize_null(loading)

        return {'loading': loading, 'loading_a': loading_a, 'loading_b': loading_b, 'loading_c': loading_c}

    def get_devices_loading(self, devices_number: Union[List, None]=None) -> pd.DataFrame:
        """
        Get loading percent of multiple devices
        :param devices_number: List of device numbers
        :return: DataFrame of devices with overload <device_number, loading_a, loading_b, loading_c>
        """
        if devices_number is None:
            devices_number = self.get_devices()['device_number'].tolist()

        loadings = []
        for device_number in devices_number:
            loading = self.get_device_loading(device_number)
            loading['device_number'] = device_number
            loadings.append(loading)
        df = pd.DataFrame(loadings)
        df = df[['device_number'] + [col for col in df.columns if col != 'device_number']]
        return df

    def get_device_load(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices) -> pd.DataFrame:
        """
        Get load of a device
        :param device_number: Union[str, int] device number
        :param device_type: (Optional) cympy.enums.DeviceType
        :return: Dict of load {'mw_a': mw_a, 'mw_b': mw_b, 'mw_c': mw_c, 'mw_tot': mw_tot, 'mvar_a': mvar_a, 'mvar_b': mvar_b, 'mvar_c': mvar_c, 'mvar_tot': mvar_tot}
        """

        # self.check_and_initialize_load_flow()

        device_number = str(device_number)

        mw_a = self.cympy.study.QueryInfoDevice('MWA', device_number, device_type)
        mw_b = self.cympy.study.QueryInfoDevice('MWB', device_number, device_type)
        mw_c = self.cympy.study.QueryInfoDevice('MWC', device_number, device_type)
        mw_tot = self.cympy.study.QueryInfoDevice('MWTOT', device_number, device_type)
        mvar_a = self.cympy.study.QueryInfoDevice('MVARA', device_number, device_type)
        mvar_b = self.cympy.study.QueryInfoDevice('MVARB', device_number, device_type)
        mvar_c = self.cympy.study.QueryInfoDevice('MVARC', device_number, device_type)
        mvar_tot = self.cympy.study.QueryInfoDevice('MVARTOT', device_number, device_type)

        mw_a = self.sanitize_null(mw_a)
        mw_b = self.sanitize_null(mw_b)
        mw_c = self.sanitize_null(mw_c)
        mw_tot = self.sanitize_null(mw_tot)
        mvar_a = self.sanitize_null(mvar_a)
        mvar_b = self.sanitize_null(mvar_b)
        mvar_c = self.sanitize_null(mvar_c)
        mvar_tot = self.sanitize_null(mvar_tot)

        return {
            'mw_tot': mw_tot, 'mw_a': mw_a, 'mw_b': mw_b, 'mw_c': mw_c,
            'mvar_tot': mvar_tot,  'mvar_a': mvar_a, 'mvar_b': mvar_b, 'mvar_c': mvar_c,
        }

    def get_devices_load(self, devices_num: Union[List, None]=None) -> pd.DataFrame:
        """
        Get load of multiple devices
        :param devices_num: List of device numbers
        :return: DataFrame of devices with load <device_number, mw_a, mw_b, mw_c, mw_tot, mvar_a, mvar_b, mvar_c, mvar_tot>
        """
        if devices_num is None:
            devices_num = self.get_devices()['device_number'].tolist()

        loads = []
        for device_num in devices_num:
            load = self.get_device_load(device_num)
            load['device_number'] = device_num
            loads.append(load)
        df = pd.DataFrame(loads)
        df = df[['device_number'] + [col for col in df.columns if col != 'device_number']]
        return df

    def get_device_distance(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices) -> pd.DataFrame:
        """
        Get distance of a device
        :param device_number: Union[str, int] device number
        :param device_type: (Optional) cympy.enums.DeviceType
        :return: Distance: float|None distance of the device
        """
        device_number = str(device_number)
        distance = self.cympy.study.QueryInfoDevice('Distance', device_number, device_type)
        distance = self.sanitize_null(distance)
        return distance

    def get_devices_distance(self, devices_number: List) -> pd.DataFrame:
        """
        Get distance of multiple devices
        :param devices_number: List of device numbers
        :return: DataFrame of devices with distance <device_number, distance>
        """
        if devices_number is None:
            devices_number = self.get_devices()['device_number'].tolist()

        distance = {}
        distances = []
        for device_number in devices_number:
            distance['distance'] = self.get_device_distance(device_number)
            distance['device_number'] = device_number
            distances.append(distance)
        df = pd.DataFrame(distances)
        df = df[['device_number'] + [col for col in df.columns if col != 'device_number']]
        return df

    def get_unbalanced_devices(self, devices_number: Union[List, None]=None) -> pd.DataFrame:
        """
        Get unbalanced devices based on voltage magnitude
        :param devices_num: List of device numbers
        :return: DataFrame of unbalanced devices <device_number, v_diff_max, v_mean, v_a, v_b, v_c>
        """
        if devices_number is None:
            devices_number = self.get_devices()['device_number'].tolist()

        unbalanced_devices = []
        voltage_df = self.get_devices_voltage(devices_number)
        # convert voltage to float
        voltage_df['v_a'] = voltage_df['v_a'].astype(float)
        voltage_df['v_b'] = voltage_df['v_b'].astype(float)
        voltage_df['v_c'] = voltage_df['v_c'].astype(float)
        voltage_df['v_mean'] = voltage_df[['v_a', 'v_b', 'v_c']].mean(axis=1)
        voltage_df['v_diff_max'] = voltage_df[['v_a', 'v_b', 'v_c']].abs().max(axis=1) - voltage_df['v_mean'] / voltage_df['v_mean'] * 100

        unbalanced_devices = voltage_df[voltage_df['v_diff_max'] > 0]

        return unbalanced_devices

    def sanitize_null(self, value):
        """
        Sanitize null values, return None if value is empty string, otherwise return float value
        :param value: Union[str, int]|float value
        :return: float|None
        """
        return None if value == '' else float(value)

    def get_device_info(self, device_number: Union[str, int], device_type: Union[cympy.enums.DeviceType, cympy.enums.DeviceType.AllDevices] = cympy.enums.DeviceType.AllDevices, keywords: Union[str, List]='', precision: int = 16) -> pd.DataFrame:
        device_number = str(device_number)
        if keywords:
            if isinstance(keywords, str):
                keywords = [keywords]
            device_info = {}
            for keyword in keywords:
                value = self.cympy.study.QueryInfoDevice(keyword, device_number, device_type, precision)
                device_info[keyword] = value
            return device_info
        if not self._keywords:
            _ = self.keywords
        all_keywords = self._keywords
        device_info = {'name': [], 'value': [], 'description': [], 'header': []}
        for keyword in all_keywords:
            value = self.cympy.study.QueryInfoDevice(keyword['keyword'], device_number, device_type)
            if value:
                device_info['name'].append(keyword['keyword'])
                device_info['value'].append(value)
                device_info['description'].append(keyword['description'])
                device_info['header'].append(keyword['header'])

        device_info = pd.DataFrame(device_info)
        return device_info

    def get_node_info(self, node_id: Union[str, int], keywords: Union[str, List]='') -> pd.DataFrame:
        """
        Get node information
        :param node_id: Union[str, int] node id
        :param keywords: str|List of keywords
        :return: DataFrame of node information
        """
        node_id = str(node_id)
        if keywords:
            if isinstance(keywords, str):
                keywords = [keywords]
            node_info = {}
            for keyword in keywords:
                value = self.cympy.study.QueryInfoNode(keyword, node_id)
                node_info[keyword] = value
            return node_info
        if not self._keywords:
            _ = self.keywords
        all_keywords = self._keywords
        node_info = {'name': [], 'value': [], 'description': [], 'header': []}
        for keyword in all_keywords:
            value = self.cympy.study.QueryInfoNode(keyword['keyword'], node_id)
            if value:
                node_info['name'].append(keyword['keyword'])
                node_info['value'].append(value)
                node_info['description'].append(keyword['description'])
                node_info['header'].append(keyword['header'])

        node_info = pd.DataFrame(node_info)
        return node_info

    def get_item_info(self, item_id: Union[str, int], item_type: Union[cympy.study.Device, cympy.study.Instrument or cympy.study.Node], keywords: Union[str, List]='') -> pd.DataFrame: # type: ignore
        """
        Get item information
        :param item_id: Union[str, int] item id
        :param item_type: cympy.study.Device|cympy.study.Instrument|cympy.study.Node
        :param keywords: str|List of keywords
        :return: DataFrame of item information
        """
        # TODO: Implement get_item_info
        pass

    def get_device_keywords(self, device_number: Union[str, int], device_type: cympy.enums.DeviceType) -> pd.DataFrame:
        """
        Get keywords related to a device
        :param device_number:
        :param device_type:
        :return:
        """
        if device_type in self._device_related_keywords:
            return self._device_related_keywords[device_type]
        if len(self._keywords) == 0:
            _ = self.keywords
        all_keywords = pd.DataFrame(self._keywords)['keyword'].tolist()
        releated_keywords = []
        for keyword in all_keywords:
            info = self.cympy.study.QueryInfoDevice(keyword, device_number, device_type)
            if info:
                releated_keywords.append(keyword)
        self._device_related_keywords[device_type] = releated_keywords
        return releated_keywords

    @property
    def keywords(self):
        if self._keywords:
            return pd.DataFrame(self._keywords)
        _keywords = self.cympy.app.ListKeywords()
        sanitized_keywords = []
        for _keyword in _keywords:
            keyword = _keyword.Name
            description = _keyword.Description
            display_unit = _keyword.Unit
            header = _keyword.Header
            is_read_only = _keyword.IsReadOnly
            is_user_defined = _keyword.IsUserDefined
            type = _keyword.Type
            sanitized_keywords.append({
                "keyword": keyword,
                "description": description,
                "display_unit": display_unit,
                "header": header,
                "is_read_only": is_read_only,
                "is_user_defined": is_user_defined,
                "type": type,
            })
        self._keywords = sanitized_keywords
        return pd.DataFrame(self._keywords)

    def load_flow(self, *args, **kwargs):
        """
        Run load flow
        :param args:
        :param kwargs:
        :return:
        """
        lf = self.cympy.sim.LoadFlow()
        lf.Run()
        self.load_flow_initialized = True

    def add_profiles(self, profile_path: str, convert_to_df: bool = True, skip_empty_table: bool = True) -> Union[None, Dict[str, pd.DataFrame]]:
        """
        Add load profiles in the study
        :param profile_path: str, path to the profile file
        :param convert_to_df: bool, convert the profile to dict of pandas DataFrame
        :return: None|Dict of pandas DataFrame representing the profile tables <table_name, pd.DataFrame>
        """
        ext = os.path.splitext(profile_path)[-1]
        import cympy.db # type: ignore
        if ext == '.mdb':
            data_source = cympy.db.MDBDataSource()
            data_source.Path = profile_path
        else:
            raise ValueError("Profile file format is not supported.")

        pbci = cympy.db.LoadProfileConnectionInformation()
        pbci.Profile = data_source
        cympy.db.ConnectLoadProfile(pbci)
        conn = cympy.db.GetCurrentLoadProfileConnection()

        if convert_to_df:
            import sqlalchemy as sa # type: ignore
            from sqlalchemy import inspect # type: ignore
            connection_string = (
                r"DRIVER={Microsoft Access Driver (*.mdb, *.accdb)};"
                fr"DBQ={profile_path};"
                r"ExtendedAnsiSQL=1;")
            connection_url = sa.engine.URL.create(
                "access+pyodbc",
                query={"odbc_connect": connection_string}
            )
            engine = sa.create_engine(connection_url)
            inspector = inspect(engine)
            table_names = inspector.get_table_names()
            dfs = {}
            for table_name in table_names:
                df = pd.read_sql_table(table_name, engine)
                if skip_empty_table and not df.empty:
                    dfs[table_name] = df
            return dfs

    def load_flow_with_profiles(self, profile_path, *args, **kwargs):
        if cympy.db.GetCurrentLoadProfileConnection() is None:
            self.add_profiles(profile_path)

        lf_with_profiles = cympy.sim.LoadFlowWithProfiles()
        lf_with_profiles.Run()

    def get_reports(self) -> pd.DataFrame:
        """
        Get all available report names in the study
        :return: DataFrame of reports, <Name>, <Title>, <Category>, <StyleSheet>
        """
        all_reports = self.cympy.rm.ListReports()
        reports = []
        for report in all_reports:
            reports.append({
                "Name": report.Name,
                "Title": report.Title,
                "Category": report.Category,
                "StyleSheet": report.StyleSheet,
            })
        return pd.DataFrame(reports)

    def get_report(self, report_name: str):
        """
        Get report by name
        :param report_name: str report name
        :return: cympy.rm.Report
        """
        return self.cympy.rm.GetReport(report_name)



    def get_loads(self):
        """
        Get all loads info in the study from 'Loads' report
        :return: DataFrame of loads
        """
        load_report = self.get_report('Loads')
        if load_report:
            networks = self.cympy.study.ListNetworks()
            load_report.Show(networks, cympy.enums.ReportModeType.CSV)

    def info(self):
        # TODO: Add more information
        pass

    def __repr__(self):
        return f"CYME study: {self.study_path}"

    def __str__(self):
        return f"CYME study: {self.study_path}"

    def create_server(self, recreate: bool = False):
        """
        Create a Cympy server
        """
        if self.client is None:
            if self.server is None or recreate:
                def getter_func(params):
                    # TODO: Implement getter function for sending defined data to client
                    return self.get_device_property(params['data_name'], params['device_number'])
                def setter_func(data):
                   return self.set_device_property(data['value'], data['data_name'], data['device_number'])
                self.server = Server(getter_func, setter_func, embedded=self.embedded)
            else:
                logger.warning("Server is already created.")
        else:
            logger.warning("Client is already created, cannot create server.")
        return self.server

    def connect_server(self, server_address: str, server_port: int = 12345, reconnect: bool = False):
        """
        Create a Cympy client
        """
        if self.server is None:
            if self.client is None or reconnect:
                def getter_func(params):
                    return self.get_device_property(params['data_name'], params['device_number'])
                self.client = Client(getter_func, server_address, server_port, embedded=self.embedded)
            else:
                logger.warning("Client is already created.")
        else:
            logger.warning("Server is already created, cannot create client.")
        return self.client

    def post_data_to_server(self, data: Dict):
        """
        Post data from client to server
        """
        if self.server is not None:
            logger.warning("Can not post data to server because you are the server.")
            return False
        if self.client is None:
            logger.warning("Communication is not established.")
            return False
        else:
            data['msg_type'] = 'request'
            data['request_type'] = 'post'
            return self.client.request(data)

    # def post_data_to_client(self, data: Dict):
    #     """
    #     Post data from server to client
    #     """
    #     if self.client is not None:
    #         logger.warning("Can not post data to client because you are the client.")
    #         return False
    #     if self.server is None:
    #         logger.warning("Communication is not established.")
    #         return False
    #     else:
    #         data['msg_type'] = 'request'
    #         data['request_type'] = 'post'
    #         return self.server.request(data)

    def get_data_from_server(self, params: Dict):
        """
        Get data from server
        """
        if self.server is not None:
            logger.warning("Can not request data from server because you are the server.")
            return False
        if self.client is None:
            logger.warning("Communication is not established.")
            return False
        else:
            params['msg_type'] = 'request'
            params['request_type'] = 'get'
            if self.client.request(params):
                return self.client.handle_from_server()

    # def get_data_from_client(self, params: Dict):
    #     """
    #     Get data from client
    #     """
    #     if self.client is not None:
    #         logger.warning("Can not request data from client because you are the client.")
    #         return False
    #     if self.server is None:
    #         logger.warning("Communication is not established.")
    #         return False
    #     else:
    #         params['msg_type'] = 'request'
    #         params['request_type'] = 'get'
    #         return self.server.request(params)