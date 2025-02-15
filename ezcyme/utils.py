import inspect
import os
import re
import sys
import json
import pkgutil
import importlib


try:
    with open(os.path.join(os.path.dirname(__file__), 'property_path_cache.json'), 'r') as f:
        _property_path_cache = json.load(f)
except:
    _property_path_cache = {}


def add_cympy_path():
    raw_cympy_paths = os.environ["CYMPY_PATH"].split(";")
    cympy_paths = []
    for raw_cympy_path in raw_cympy_paths:
        if os.path.basename(raw_cympy_path) == 'cympy':
            parent_path = os.path.dirname(raw_cympy_path)
            cympy_paths.append(parent_path)

    for cympy_path in cympy_paths:
        if cympy_path not in sys.path:
            sys.path.append(cympy_path)
    for raw_cympy_path in raw_cympy_paths:
        if raw_cympy_path not in sys.path:
            sys.path.append(raw_cympy_path)

def parse_getter_setter_paths(cls):
    # Get the source code of the class
    source_code = inspect.getsource(cls)

    # Regular expressions to match getter and setter methods
    getter_re = re.compile(
        r'def \w+\(self\):\s+return .+\.GetValue\((\'\.\'\.join\(filter\(None, \(self\._path, \'(\w+)\'\)\)\))\)')
    setter_re = re.compile(
        r'def \w+\(self, \w+\):\s+self\._cympyObject\.SetValue\(\w+.*,.+(\'\.\'\.join\(filter\(None, \(self\._path, \'(\w+)\'\)\)\))\)')

    # Find all getter and setter methods
    getters = getter_re.findall(source_code)
    setters = setter_re.findall(source_code)

    # Create a dictionary to store the results
    paths = {}

    for path, property_id in getters:
        paths[property_id] = {'getter_path': path}

    for path, property_id in setters:
        if property_id in paths:
            paths[property_id]['setter_path'] = path
        else:
            paths[property_id] = {'setter_path': path}

    return paths

def get_property_paths():
    # Get all properties from the properties module
    add_cympy_path()
    import cympy.properties.properties
    properties = inspect.getmembers(sys.modules['cympy.properties.properties'], inspect.isclass)

    # Create a dictionary to store the results
    property_paths = {}

    for name, cls in properties:
        print(name)
        property_paths[name] = parse_getter_setter_paths(cls)

    return property_paths


def get_submodules(package_name):
    # Import the package
    package = importlib.import_module(package_name)

    # List to store submodule names
    submodules = []

    # Iterate through the package to find submodules
    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.ispkg:
            submodules.append(module_info.name)
        else:
            submodules.append(module_info.name)

    return submodules


def import_submodules(package_name):
    submodules = get_submodules(package_name)
    imported_submodules = {}

    for submodule in submodules:
        full_submodule_name = f"{package_name}.{submodule}"
        imported_submodules[submodule] = importlib.import_module(full_submodule_name)

    return imported_submodules


# if __name__ == '__main__':
    # _property_path_cache = get_property_paths()
    # with open('property_path_cache.json', 'w') as f:
    #     json.dump(_property_path_cache, f, indent=4)