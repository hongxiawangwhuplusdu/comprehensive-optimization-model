import pandapower as pp # type: ignore
import pandas as pd
import logging


logger = logging.getLogger(__name__)


# _CYME_PP_NODE_CONFIGS = {
#     'NodeId': {'header': 'name', 'dtype': str},
#     'KVLLBase': {'header': 'vn_kv', 'dtype': float},
#     # 'NodeId': {'header': 'index', 'dtype': int},
#     'placeholder1': {'header': 'type', 'default': 'n', 'dtype': str},
#     'placeholder2': {'header': 'max_vm_pu', 'default': 1.05, 'dtype': float},
#     'placeholder3': {'header': 'min_vm_pu', 'default': 0.95, 'dtype': float},
# }

# reviewed
_CYME_PP_BUS_CONFIGS = {
    'NodeId': {'header': 'name', 'dtype': str},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
    # 'NodeId': {'header': 'index', 'dtype': int},
    'placeholder1': {'header': 'type', 'default': 'n', 'dtype': str},
    'placeholder2': {'header': 'max_vm_pu', 'default': 1.2, 'dtype': float},
    'placeholder3': {'header': 'min_vm_pu', 'default': 0.8, 'dtype': float},
}

# reviewed
_CYME_PP_ASYMMETRIC_LOADS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'SpotKWA': {'header': 'p_a_mw', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kW to MW
    'SpotKWB': {'header': 'p_b_mw', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kW to MW
    'SpotKWC': {'header': 'p_c_mw', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kW to MW
    'SpotKVARA': {'header': 'q_a_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'SpotKVARB': {'header': 'q_b_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'SpotKVARC': {'header': 'q_c_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'TotalKVA': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVA to MVA
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
    'LoadConfig': {'header': 'load_type', 'dtype': str},
}   # Note: unit needs to be converted from kW and kVAR to MW and MVAR


# need review and test; since pandapower does not support unbalanced line and single phase line, so may need to convert the unbalanced line to transposed line
# https://github.com/e2nIEE/pandapower/issues/1518#issuecomment-1372106359
_CYME_PP_LINES_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'FromNodeId': {'header': 'from_bus', 'dtype': str, 'get_pp_bus_index': int},
    'ToNodeId': {'header': 'to_bus', 'dtype': str, 'get_pp_bus_index': int},
    'placeholder1': {'header': 'length_km', 'default': 1, 'dtype': float},   # Note: simply ignore the length of the line, so set it to 1
    'LineRa': {'header': 'r_a_ohm_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRb': {'header': 'r_b_ohm_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRc': {'header': 'r_c_ohm_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'placeholder2': {'header': 'r_ohm_per_km_self', 'use_col': ['LineRa', 'LineRb', 'LineRc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineRmab': {'header': 'r_ab_ohm_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRmac': {'header': 'r_ac_ohm_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRmbc': {'header': 'r_bc_ohm_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'placeholder3': {'header': 'r_ohm_per_km_mutual', 'use_col': ['LineRmab', 'LineRmac', 'LineRmbc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineXa': {'header': 'x_a_ohm_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXb': {'header': 'x_b_ohm_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXc': {'header': 'x_c_ohm_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'placeholder4': {'header': 'x_ohm_per_km_self', 'use_col': ['LineXa', 'LineXb', 'LineXc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineXmab': {'header': 'x_ab_ohm_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXmac': {'header': 'x_ac_ohm_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXmbc': {'header': 'x_bc_ohm_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'placeholder5': {'header': 'x_ohm_per_km_mutual', 'use_col': ['LineXmab', 'LineXmac', 'LineXmbc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineGa': {'header': 'g_a_us_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineGb': {'header': 'g_b_us_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineGc': {'header': 'g_c_us_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'placeholder6': {'header': 'g_us_per_km_self', 'use_col': ['LineGa', 'LineGb', 'LineGc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineGmab': {'header': 'g_ab_us_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineGmac': {'header': 'g_ac_us_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineGmbc': {'header': 'g_bc_us_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'placeholder7': {'header': 'g_us_per_km_mutual', 'use_col': ['LineGmab', 'LineGmac', 'LineGmbc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineBa': {'header': 'b_a_us_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineBb': {'header': 'b_b_us_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineBc': {'header': 'b_c_us_per_km_self', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'placeholder8': {'header': 'b_us_per_km_self', 'use_col': ['LineBa', 'LineBb', 'LineBc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'LineBmab': {'header': 'b_ab_us_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineBmac': {'header': 'b_ac_us_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineBmbc': {'header': 'b_bc_us_per_km_mutual', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'placeholder9': {'header': 'b_us_per_km_mutual', 'use_col': ['LineBmab', 'LineBmac', 'LineBmbc'], 'aggregate': 'mean', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'placeholder10': {'header': 'c_nf_per_km', 'default': 0, 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'NomAmpEqRating1A': {'header': 'max_i_a_ka', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from A to kA
    'NomAmpEqRating1B': {'header': 'max_i_b_ka', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from A to kA
    'NomAmpEqRating1C': {'header': 'max_i_c_ka', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from A to kA
    'placeholder11': {'header': 'max_i_ka', 'use_col': ['NomAmpEqRating1A', 'NomAmpEqRating1B', 'NomAmpEqRating1C'], 'aggregate': 'sum', 'dtype': float},    # Note: simply ignore the length of the line, so set it to 0
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

# reviewed
_CYME_PP_TRANSFORMERS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'FromNodeId': {'header': 'hv_bus', 'dtype': str, 'get_pp_bus_index': int},
    'ToNodeId': {'header': 'lv_bus', 'dtype': str, 'get_pp_bus_index': int},
    'NomKVATot': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVA to MVA
    'XfoKVLL1': {'header': 'vn_hv_kv', 'dtype': float},
    'XfoKVLL2': {'header': 'vn_lv_kv', 'dtype': float},
    'placeholder1': {'header': 'vkr_percent', 'default': 100, 'dtype': float},
    'placeholder2': {'header': 'vk_percent', 'default': 100, 'dtype': float},
    'placeholder3': {'header': 'i0_percent', 'default': 0, 'dtype': float},
    'placeholder4': {'header': 'pfe_kw', 'default': 0, 'dtype': float},
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

_CYME_PP_SWITCHES_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'NodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},    # Note: for now, simply model the bus switch
    'placeholder1': {'header': 'element', 'use_col': 'NodeId', 'dtype': str},    # Note: for now, simply model the bus switch
    'placeholder2': {'header': 'et', 'default': 'b', 'dtype': str},    # Note: for now, simply model the bus switch
    'EqState': {'header': 'closed', 'value_mapping': {'Open': False, 'Close': True}, 'dtype': bool},    # Note: 'closed' is the opposite of 'open' in cyme
    'ProtAmps': {'header': 'in_ka', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from A to kA
}   # defualt element is 'b' (bus), default et is 'l' (between bus and line)


# reviewed
_CYME_PP_SHUNTS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'CapKVARA': {'header': 'q_a_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVARB': {'header': 'q_b_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVARC': {'header': 'q_c_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVART': {'header': 'q_mvar', 'unit_scale': 1e-3, 'dtype': float},    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVLN': {'header': 'vn_kv', 'dtype': float},
    'EqStatus': {'header': 'in_service', 'dtype': bool},
}

# reviewed
_CYME_PP_EXT_GRID_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'NodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'placeholder1': {'header': 'in_service', 'default': True, 'dtype': bool},
    'placeholder2': {'header': 'max_p_mw', 'default': 200, 'dtype': float},
    'placeholder3': {'header': 'min_p_mw', 'default': -200, 'dtype': float},
    'placeholder4': {'header': 'max_q_mvar', 'default': 200, 'dtype': float},
    'placeholder5': {'header': 'min_q_mvar', 'default': -200, 'dtype': float},
}

# reviewed
_CYME_PP_SGEN_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'DCPVDCActiveGenerationChannel1': {'header': 'p_mw', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kW to MW
    'DCPVDCRatedPowerChannel1': {'header': 'max_p_mw', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kW to MW
    'ConverterNominalRating': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kVA to MVA
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

# reviewed
_CYME_PP_STORAGE_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'DERActiveGeneration': {'header': 'p_mw', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kW to MW
    'BESSSOC': {'header': 'soc_percent', 'dtype': float},
    'BESSRatedEnergy': {'header': 'max_e_mwh', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kWh to MWh
    'ConverterNominalRating': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kVA to MVA
    'BESSMaxChargPower': {'header': 'max_p_mw', 'unit_scale': 1e-3, 'dtype': float},   # Note: unit needs to be converted from kW to MW
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}


_CYME_PP_MODEL_MAPPINGS = {
    'Node': {'model_name': 'bus', 'config': _CYME_PP_BUS_CONFIGS},
    # 'Bus': {'model_name': 'bus', 'config': _CYME_PP_BUS_CONFIGS},
    'SpotLoad': {'model_name': 'asymmetric_load', 'config': _CYME_PP_ASYMMETRIC_LOADS_CONFIGS},
    'OverheadLine': {'model_name': 'line', 'config': _CYME_PP_LINES_CONFIGS},
    'OverheadLineUnbalanced': {'model_name': 'line', 'config': _CYME_PP_LINES_CONFIGS},
    'OverheadByPhase': {'model_name': 'line', 'config': _CYME_PP_LINES_CONFIGS},
    'Transformer': {'model_name': 'trafo', 'config': _CYME_PP_TRANSFORMERS_CONFIGS},
    # 'Regulator': {'model_name': 'trafo', 'config': _CYME_PP_TRANSFORMERS_CONFIGS},  # TODO: skip the regulator for now!
    'ShuntCapacitor': {'model_name': 'shunt', 'config': _CYME_PP_SHUNTS_CONFIGS},
    'Switch': {'model_name': 'switch', 'config': _CYME_PP_SWITCHES_CONFIGS},
    'Source': {'model_name': 'ext_grid', 'config': _CYME_PP_EXT_GRID_CONFIGS},
    'Photovoltaic': {'model_name': 'sgen', 'config': _CYME_PP_SGEN_CONFIGS},
    'BESS': {'model_name': 'storage', 'config': _CYME_PP_STORAGE_CONFIGS},
}


def _query_cyme_device_info(cyme_study, device, cyme_header, config):
    """
    Query the cyme info for the specified device type
    :param cyme_study: ezcyme.EzCyme
    :param cyme_device_type: str
    :return: pd.DataFrame
    """
    info = cyme_study.get_device_info(device['device_number'], device['device_type_id'], cyme_header)
    info = info.get(cyme_header)
    if info == "":
        info = 0
    if 'value_mapping' in config and info in config['value_mapping']:
        info = config['value_mapping'][info]
    return info


def get_sanitized_cyme_device_info(cyme_study, device, cyme_header, config):
    """
    Get the sanitized cyme info for the specified device type
    :param cyme_study: ezcyme.EzCyme
    :param cyme_device_type: str
    :return: depends on the config
    """
    try:
        info = _query_cyme_device_info(cyme_study, device, cyme_header, config)
    except:
        # if the keyword is not available in the cyme study, first check if this keyword could be derived from other keywords
        if 'use_col' in config:
            tmp_cyme_headers = config['use_col']
        else:
            tmp_cyme_headers = cyme_header

        # obtained cyme_header could be a list of strings or a single string
        # then query the info from the cyme study, if there is aggregation method, apply the aggregation method based on the use_col
        # during the loop, set the data type of the info, if the info is not available, use the default value
        if isinstance(tmp_cyme_headers, str):
            tmp_cyme_headers = [tmp_cyme_headers]
        tmp_infos = []
        for tmp_cyme_header in tmp_cyme_headers:
            try:
                info = _query_cyme_device_info(cyme_study, device, tmp_cyme_header, config)
            except:
                info = config.get('default')

            info = config['dtype'](info)
            tmp_infos.append(info)

        if 'aggregate' in config:
            if config['aggregate'] == 'mean':
                info = sum(tmp_infos) / len(tmp_infos)
            elif config['aggregate'] == 'sum':
                info = sum(tmp_infos)
            else:
                raise ValueError(f"Unsupported aggregate method {config['aggregate']}")
        else:
            info = tmp_infos[0]
    return info


def get_sanitized_cyme_node_info(cyme_study, node, cyme_header, config):
    """
    Get the sanitized cyme info for the specified device type
    :param cyme_study: ezcyme.EzCyme
    :param cyme_device_type: str
    :return: depends on the config
    """
    # if the keyword is not available in the cyme study, first check if this keyword could be derived from other keywords
    if 'use_col' in config:
        tmp_cyme_headers = config['use_col']
    else:
        tmp_cyme_headers = cyme_header
    # obtained cyme_header could be a list of strings or a single string
    # then query the info from the cyme study, if there is aggregation method, apply the aggregation method based on the use_col
    # during the loop, set the data type of the info, if the info is not available, use the default value

    if isinstance(tmp_cyme_headers, str):
        tmp_cyme_headers = [tmp_cyme_headers]
    tmp_infos = []
    for tmp_cyme_header in tmp_cyme_headers:
        try:
            info = cyme_study.get_node_info(node['node_id'], tmp_cyme_header)
            info = info.get(tmp_cyme_header)
            if info == "":
                info = 0
        except:
            info = config.get('default')

        info = config['dtype'](info)
        tmp_infos.append(info)

    if 'aggregate' in config:
        if config['aggregate'] == 'mean':
            info = sum(tmp_infos) / len(tmp_infos)
        elif config['aggregate'] == 'sum':
            info = sum(tmp_infos)
        else:
            raise ValueError(f"Unsupported aggregate method {config['aggregate']}")
    else:
        info = tmp_infos[0]
    return info


def get_cyme_devices(cyme_study, include_node=True):
    """
    Get the devices of the specified type in the cyme study
    :param cyme_study: ezcyme.EzCyme
    :param cyme_device_type: str
    :return: pd.DataFrame
    """
    devices = cyme_study.get_devices()
    cyme_devices = {}
    for idx, device in devices.iterrows():
        cyme_device_type = device['device_type_enum']
        if cyme_device_type not in _CYME_PP_MODEL_MAPPINGS:
            logger.warning(f"Device type {cyme_device_type} is not supported now, skip this device.")
            continue
        device_configs = _CYME_PP_MODEL_MAPPINGS[cyme_device_type]['config']
        cyme_device_info = {}
        for cyme_header, config in device_configs.items():
            info = get_sanitized_cyme_device_info(cyme_study, device, cyme_header, config)
            cyme_device_info[cyme_header] = info
        if cyme_device_type not in cyme_devices:
            cyme_devices[cyme_device_type] = []
        cyme_devices[cyme_device_type].append(cyme_device_info)
    res_cyme_devices = {}
    for device_type, cyme_device, in cyme_devices.items():
        res_cyme_devices[device_type] = pd.DataFrame(cyme_device)

    if include_node:
        nodes = cyme_study.get_nodes()
        cyme_nodes = {}
        for idx, node in nodes.iterrows():
            cyme_node_info = {}
            for cyme_header, config in _CYME_PP_BUS_CONFIGS.items():
                info = get_sanitized_cyme_node_info(cyme_study, node, cyme_header, config)
                cyme_node_info[cyme_header] = info
            if 'Node' not in cyme_nodes:
                cyme_nodes['Node'] = []
            cyme_nodes['Node'].append(cyme_node_info)
        res_cyme_nodes = {}
        for node_type, cyme_node, in cyme_nodes.items():
            res_cyme_nodes[node_type] = pd.DataFrame(cyme_node)
        res_cyme_devices.update(res_cyme_nodes)

    return res_cyme_devices


def convert_devices(cyme_study):
    """
    Convert the loads in the cyme study to pandapower format
    :param cyme_study: ezcyme.EzCyme
    :return: pandapower.net
    """
    cyme_devices = get_cyme_devices(cyme_study)
    pp_devices = {}
    for cyme_device_type, cyme_device in cyme_devices.items():
        if cyme_device_type not in _CYME_PP_MODEL_MAPPINGS:
            logger.warning(f"Device type {cyme_device_type} is not supported now, use Node instead.")
            continue
        cyme_pp_configs = _CYME_PP_MODEL_MAPPINGS[cyme_device_type]['config']
        cyme_pp_header_mappings = {}
        pp_need_unit_convert = {}
        for cyme_header, pp_config in cyme_pp_configs.items():
            cyme_pp_header_mappings[cyme_header] = pp_config['header']
            if 'unit_scale' in pp_config:
                pp_need_unit_convert[pp_config['header']] = pp_config['unit_scale']

        pp_device = cyme_device.rename(columns=cyme_pp_header_mappings)

        # fill all "" with None
        pp_device = pp_device.replace("", None)
        for pp_header, unit_convert in pp_need_unit_convert.items():
            pp_device[pp_header] = pp_device[pp_header].astype('float') * unit_convert

        # cyme device_type string to pandapower device_type string
        pp_device_type = _CYME_PP_MODEL_MAPPINGS[cyme_device_type]['model_name']
        if pp_device_type not in pp_devices:
            pp_devices[pp_device_type] = pp_device
        else:
            pp_devices[pp_device_type] = pd.concat([pp_devices[pp_device_type], pp_device], ignore_index=True)

    return pp_devices


def convert_to_transposed_line(pp_line):
    """
    Convert the not transposed line to three-phase transposed line
    :param pp_line: pd.DataFrame
    :return: pd.DataFrame
    """
    # convert the not transposed line
    print(pp_line)

def to_pandapower(cyme_study):
    """
    Convert the cyme study to pandapower network
    :param cyme_study: ezcyme.EzCyme
    :return: pandapower.net
    """
    pp_devices = convert_devices(cyme_study)
    # convert the not transposed line to three-phase transposed line
    pp_devices['line'] = convert_to_transposed_line(pp_devices['line'])

    pp_net = pp.create_empty_network()
    # for each type of device, convert to pandapower format using create functions, if the parameters are not available, use the default values

    # create buses first to avoid the error of missing buses
    buses = pp_devices.pop('bus')
    for idx, row in buses.iterrows():
        pp.create_bus(pp_net, **row.to_dict())

    for device_type, pp_device in pp_devices.items():
        for idx, row in pp_device.iterrows():
            if device_type == 'asymmetric_load':
                row['bus'] = pp.get_element_index(pp_net, 'bus', row['bus'])
                pp.create_asymmetric_load(pp_net, **row.to_dict())
            elif device_type == 'line':
                row['from_bus'] = pp.get_element_index(pp_net, 'bus', row['from_bus'])
                row['to_bus'] = pp.get_element_index(pp_net, 'bus', row['to_bus'])
                pp.create_line_from_parameters(pp_net, **row.to_dict())
            elif device_type == 'trafo':
                row['hv_bus'] = pp.get_element_index(pp_net, 'bus', row['hv_bus'])
                row['lv_bus'] = pp.get_element_index(pp_net, 'bus', row['lv_bus'])
                pp.create_transformer_from_parameters(pp_net, **row.to_dict())
            elif device_type == 'shunt':
                row['bus'] = pp.get_element_index(pp_net, 'bus', row['bus'])
                pp.create_shunt(pp_net, **row.to_dict())
            elif device_type == 'switch':
                row['bus'] = pp.get_element_index(pp_net, 'bus', row['bus'])
                row['element'] = pp.get_element_index(pp_net, 'bus', row['element'])
                pp.create_switch(pp_net, **row.to_dict())
            elif device_type == 'ext_grid':
                row['bus'] = pp.get_element_index(pp_net, 'bus', row['bus'])
                pp.create_ext_grid(pp_net, **row.to_dict())
            elif device_type == 'sgen':
                row['bus'] = pp.get_element_index(pp_net, 'bus', row['bus'])
                pp.create_sgen(pp_net, **row.to_dict())
            elif device_type == 'storage':
                row['bus'] = pp.get_element_index(pp_net, 'bus', row['bus'])
                pp.create_storage(pp_net, **row.to_dict())
            else:
                logger.warning(f"Device type {device_type} is not supported in pandapower")

    return pp_net


if __name__ == "__main__":
    from ezcyme import EzCyme
    cyme = EzCyme(r'IEEE_123_node_test_feeder_ori.sxst')
    pp_devices = convert_devices(cyme)
    # pp_net1 = to_pandapower(cyme)
    # pp.runpp(pp_net)
    #
    # pp_net2 = pp.converter.from_mpc(r'F:\DERMS\case_ieee123.m', f_hz=60)
    # from ditto.store import Store
    # from ditto.readers.cyme.read import Reader
    # from ditto.writers.opendss.write import Writer
    #
    # store = Store()
    # reader = Reader(data_folder_path = r'F:\DERMS\model_db', network_file=r'F:\DERMS\model_db\network.txt',equipment_file = r'F:\DERMS\model_db\equipment.txt', load_file = r'F:\DERMS\model_db\load.txt')
    # reader.parse(store)
    # writer = Writer(output_path = r'F:\DERMS\model_db')
    # writer.write(store)

    # import re
    # pattern = re.compile(r"(New Line\.\d+-\d+ Units=km Length=)([0-9.]+)( bus1=.*)")

    # def modify_length(line):
    #     match = pattern.search(line)
    #     if match:
    #         original_length = float(match.group(2))
    #         modified_length = original_length / 0.189394
    #         return f"{match.group(1)}{modified_length:.12f}{match.group(3)}"
    #     return line


    # with open(r'F:\DERMS\model_db\Lines.dss', 'r') as file:
    #     lines = file.readlines()
    # modified_lines = [modify_length(line) for line in lines]
    # with open(r'F:\DERMS\model_db\Lines.dss', 'w') as file:
    #     for line in modified_lines:
    #         file.write(line + '\n')

