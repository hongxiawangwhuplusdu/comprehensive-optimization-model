import pandas as pd
import numpy as np
import logging

# import cympy # type: ignore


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
    'Phase': {'header': 'phase', 'dtype': str},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
    # 'NodeId': {'header': 'index', 'dtype': int},
    'placeholder1': {'header': 'type', 'default': 'n', 'dtype': str},
    'placeholder2': {'header': 'max_vm_pu', 'default': 1.2, 'dtype': float},
    'placeholder3': {'header': 'min_vm_pu', 'default': 0.8, 'dtype': float},
}

# reviewed
_CYME_PP_ASYMMETRIC_LOADS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'SpotKWA': {'header': 'p_a_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'SpotKWB': {'header': 'p_b_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'SpotKWC': {'header': 'p_c_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'SpotKVARA': {'header': 'q_a_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    'SpotKVARB': {'header': 'q_b_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    'SpotKVARC': {'header': 'q_c_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    'TotalKVA': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVA to MVA
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
    'LoadConfig': {'header': 'load_type', 'dtype': str},
}  # Note: unit needs to be converted from kW and kVAR to MW and MVAR

# need review and test; since pandapower does not support unbalanced line and single phase line, so may need to convert the unbalanced line to transposed line
# https://github.com/e2nIEE/pandapower/issues/1518#issuecomment-1372106359
_CYME_PP_LINES_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'FromNodeId': {'header': 'from_bus', 'dtype': str, 'get_pp_bus_index': int},
    'ToNodeId': {'header': 'to_bus', 'dtype': str, 'get_pp_bus_index': int},
    'placeholder1': {'header': 'length_km', 'default': 1, 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 1
    'LineRa': {'header': 'r_a_ohm_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRb': {'header': 'r_b_ohm_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRc': {'header': 'r_c_ohm_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'placeholder2': {'header': 'r_ohm_per_km_self', 'use_col': ['LineRa', 'LineRb', 'LineRc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineRab': {'header': 'r_ab_ohm_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRca': {'header': 'r_ac_ohm_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'LineRbc': {'header': 'r_bc_ohm_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total resistance and set the length to 1
    'placeholder3': {'header': 'r_ohm_per_km_mutual', 'use_col': ['LineRab', 'LineRca', 'LineRbc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineXa': {'header': 'x_a_ohm_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXb': {'header': 'x_b_ohm_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXc': {'header': 'x_c_ohm_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'placeholder4': {'header': 'x_ohm_per_km_self', 'use_col': ['LineXa', 'LineXb', 'LineXc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineXab': {'header': 'x_ab_ohm_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXca': {'header': 'x_ac_ohm_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'LineXbc': {'header': 'x_bc_ohm_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so use the total reactance and set the length to 1
    'placeholder5': {'header': 'x_ohm_per_km_mutual', 'use_col': ['LineXab', 'LineXca', 'LineXbc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineGa': {'header': 'g_a_us_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineGb': {'header': 'g_b_us_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineGc': {'header': 'g_c_us_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'placeholder6': {'header': 'g_us_per_km_self', 'use_col': ['LineGa', 'LineGb', 'LineGc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineGab': {'header': 'g_ab_us_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineGca': {'header': 'g_ac_us_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineGbc': {'header': 'g_bc_us_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'placeholder7': {'header': 'g_us_per_km_mutual', 'use_col': ['LineGab', 'LineGca', 'LineGbc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineBa': {'header': 'b_a_us_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineBb': {'header': 'b_b_us_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineBc': {'header': 'b_c_us_per_km_self', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'placeholder8': {'header': 'b_us_per_km_self', 'use_col': ['LineBa', 'LineBb', 'LineBc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'LineBab': {'header': 'b_ab_us_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineBca': {'header': 'b_ac_us_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'LineBbc': {'header': 'b_bc_us_per_km_mutual', 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'placeholder9': {'header': 'b_us_per_km_mutual', 'use_col': ['LineBab', 'LineBca', 'LineBbc'], 'aggregate': 'mean',
                     'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'placeholder10': {'header': 'c_nf_per_km', 'default': 0, 'dtype': float},
    # Note: simply ignore the length of the line, so set it to 0
    'CondAamp': {'header': 'max_i_a_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
    'CondBamp': {'header': 'max_i_b_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
    'CondCamp': {'header': 'max_i_c_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
    'placeholder11': {'header': 'max_i_ka', 'use_col': ['NomAmpEqRating1A', 'NomAmpEqRating1B', 'NomAmpEqRating1C'],
                      'aggregate': 'sum', 'dtype': float},  # Note: simply ignore the length of the line, so set it to 0
    'KVLLBase': {'header': 'vll_base_kv', 'dtype': float},
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

# reviewed
_CYME_PP_TRANSFORMERS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'FromNodeId': {'header': 'hv_bus', 'dtype': str, 'get_pp_bus_index': int},
    'ToNodeId': {'header': 'lv_bus', 'dtype': str, 'get_pp_bus_index': int},
    'NomKVATot': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVA to MVA
    'XfoKVLL1': {'header': 'vn_hv_kv', 'dtype': float},
    'XfoKVLL2': {'header': 'vn_lv_kv', 'dtype': float},
    'placeholder1': {'header': 'vkr_percent', 'default': 100, 'dtype': float},
    'placeholder2': {'header': 'vk_percent', 'default': 100, 'dtype': float},
    'placeholder3': {'header': 'i0_percent', 'default': 0, 'dtype': float},
    'placeholder4': {'header': 'pfe_kw', 'default': 0, 'dtype': float},
    'XfoVBaseFrom': {'header': 'vl_base_pri_kv', 'dtype': float},
    'XfoVBaseTo': {'header': 'vl_base_sec_kv', 'dtype': float},
    'RegByPhaseMaxRatingA': {'header': 'max_i_a_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
    'RegByPhaseMaxRatingB': {'header': 'max_i_b_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
    'RegByPhaseMaxRatingC': {'header': 'max_i_c_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

# reviewed
_CYME_PP_REGULATORS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'FromNodeId': {'header': 'from_bus', 'dtype': str, 'get_pp_bus_index': int},
    'ToNodeId': {'header': 'to_bus', 'dtype': str, 'get_pp_bus_index': int},
    'NomKVATot': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVA to MVA
    'RegTapA': {'header': 'tap_a', 'dtype': float},
    'RegTapB': {'header': 'tap_b', 'dtype': float},
    'RegTapC': {'header': 'tap_c', 'dtype': float},
    'RegBuck': {'header': 'buck_pct', 'dtype': float},
    'RegBoost': {'header': 'boost_pct', 'dtype': float},
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

_CYME_PP_SWITCHES_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'NodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},  # Note: for now, simply model the bus switch
    'FromNodeId': {'header': 'from_bus', 'dtype': str, 'get_pp_bus_index': int},
    'ToNodeId': {'header': 'to_bus', 'dtype': str, 'get_pp_bus_index': int},
    'placeholder1': {'header': 'element', 'use_col': 'NodeId', 'dtype': str},
    # Note: for now, simply model the bus switch
    'placeholder2': {'header': 'et', 'default': 'b', 'dtype': str},  # Note: for now, simply model the bus switch
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
    'EqState': {'header': 'state', 'dtype': str},
    # Note: 'closed' is the opposite of 'open' in cyme
    'ProtAmps': {'header': 'in_ka', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from A to kA
}  # defualt element is 'b' (bus), default et is 'l' (between bus and line)

SWITCH_STATE = {
    "CLOSE": {"a": "CLOSE", "b": "CLOSE", "c": "CLOSE"},
    "OPEN": {"a": "OPEN", "b": "OPEN", "c": "OPEN"},
    "A OPEN": {"a": "OPEN", "b": "CLOSE", "c": "CLOSE"},
    "B OPEN": {"a": "CLOSE", "b": "OPEN", "c": "CLOSE"},
    "C OPEN": {"a": "CLOSE", "b": "CLOSE", "c": "OPEN"},
    "AB OPEN": {"a": "OPEN", "b": "OPEN", "c": "CLOSE"},
    "AC OPEN": {"a": "OPEN", "b": "CLOSE", "c": "CLOSE"},
    "BC OPEN": {"a": "CLOSE", "b": "OPEN", "c": "CLOSE"},
}

# reviewed
_CYME_PP_SHUNTS_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
    'CapKVARA': {'header': 'q_a_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVARB': {'header': 'q_b_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVARC': {'header': 'q_c_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    'CapKVART': {'header': 'q_mvar', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVAR to MVAR
    # 'CapKVLN': {'header': 'vn_kv', 'dtype': float},
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

# reviewed
_CYME_PP_EXT_GRID_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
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
    'Phase': {'header': 'phase', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
    'DCPVDCActiveGenerationChannel1': {'header': 'p_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'DCPVDCRatedPowerChannel1': {'header': 'max_p_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'ConverterNominalRating': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVA to MVA
    'EqStatus': {'header': 'in_service', 'value_mapping': {'Connected': True, 'Disconnected': False}, 'dtype': bool},
}

# reviewed
_CYME_PP_STORAGE_CONFIGS = {
    'Id': {'header': 'name', 'dtype': str},
    'Phase': {'header': 'phase', 'dtype': str},
    'FromNodeId': {'header': 'bus', 'dtype': str, 'get_pp_bus_index': int},
    'KVLLBase': {'header': 'vn_kv', 'dtype': float},
    'DERActiveGeneration': {'header': 'p_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'BESSSOC': {'header': 'soc_percent', 'dtype': float},
    'BESSRatedEnergy': {'header': 'max_e_mwh', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kWh to MWh
    'ConverterNominalRating': {'header': 'sn_mva', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kVA to MVA
    'BESSMaxChargPower': {'header': 'max_charge_p_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'BESSMaxDiscPower': {'header': 'max_discharge_p_mw', 'unit_scale': 1e-3, 'dtype': float},
    # Note: unit needs to be converted from kW to MW
    'BESSMinSOC': {'header': 'min_soc_percent', 'dtype': float},
    'BESSMaxSOC': {'header': 'max_soc_percent', 'dtype': float},
    'BESSChargEfficiency': {'header': 'charge_efficiency', 'dtype': float},
    'BESSDiscEfficiency': {'header': 'discharge_efficiency', 'dtype': float},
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
    'Regulator': {'model_name': 'regulator', 'config': _CYME_PP_REGULATORS_CONFIGS},
    'ShuntCapacitor': {'model_name': 'shunt', 'config': _CYME_PP_SHUNTS_CONFIGS},
    'Switch': {'model_name': 'switch', 'config': _CYME_PP_SWITCHES_CONFIGS},
    'Source': {'model_name': 'ext_grid', 'config': _CYME_PP_EXT_GRID_CONFIGS},
    'Photovoltaic': {'model_name': 'pv', 'config': _CYME_PP_SGEN_CONFIGS},
    'BESS': {'model_name': 'bess', 'config': _CYME_PP_STORAGE_CONFIGS},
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
        if info == "":
            info = np.nan
        info = config['dtype'](info)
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
            if info == "":
                info = np.nan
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
                info = np.nan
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


def _to_dfs(cyme_study):
    """
    Convert the cyme study to dfs
    :param cyme_study: ezcyme.EzCyme
    :return: dict of pd.DataFrame
    """
    pp_devices = convert_devices(cyme_study)

    s_base = 1e6

    # bus
    bus = pp_devices['bus']
    bus_cols = {
        'name': 'bus_id',
        'vn_kv': 'v_ln_base',
        'phase': 'phases',
    }
    bus = bus[bus_cols.keys()]
    bus = bus.rename(columns=bus_cols)
    # bus['bus_type'] = 'PQ'
    bus['s_base'] = s_base
    bus['v_ln_base'] = bus['v_ln_base'] * 1000
    bus['phases'] = bus['phases'].str.lower()

    # slack
    slack = pp_devices['ext_grid']
    slack_cols = {
        'bus': 'bus_id',
        'name': 'name',
        'vn_kv': 'v_ln_base',
        'phase': 'phases',
    }
    slack = slack[slack_cols.keys()]
    slack = slack.rename(columns=slack_cols)
    slack['bus_type'] = 'SWING'
    slack['s_base'] = s_base
    slack['v_ln_base'] = slack['v_ln_base'] * 1000
    slack['phases'] = slack['phases'].str.lower()

    # load
    load = pp_devices['asymmetric_load']
    load_cols = {
        'bus': 'bus_id',
        'vn_kv': 'v_ln_base',
        'phase': 'phases',
        'name': 'name',
        'p_a_mw': 'pl_a',
        'p_b_mw': 'pl_b',
        'p_c_mw': 'pl_c',
        'q_a_mvar': 'ql_a',
        'q_b_mvar': 'ql_b',
        'q_c_mvar': 'ql_c',
    }
    load = load[load_cols.keys()]
    load = load.rename(columns=load_cols)
    load['bus_type'] = 'PQ'
    load['s_base'] = s_base
    load['v_ln_base'] = load['v_ln_base'] * 1000
    load['pl_a'] = load['pl_a'] * 1e6 / s_base
    load['pl_b'] = load['pl_b'] * 1e6 / s_base
    load['pl_c'] = load['pl_c'] * 1e6 / s_base
    load['ql_a'] = load['ql_a'] * 1e6 / s_base
    load['ql_b'] = load['ql_b'] * 1e6 / s_base
    load['ql_c'] = load['ql_c'] * 1e6 / s_base
    load['phases'] = load['phases'].str.lower()

    load['pl_a'] = load.apply(lambda x: 0 if 'a' in x['phases'] and np.isnan(x['pl_a']) else x['pl_a'], axis=1)
    load['pl_b'] = load.apply(lambda x: 0 if 'b' in x['phases'] and np.isnan(x['pl_b']) else x['pl_b'], axis=1)
    load['pl_c'] = load.apply(lambda x: 0 if 'c' in x['phases'] and np.isnan(x['pl_c']) else x['pl_c'], axis=1)
    load['ql_a'] = load.apply(lambda x: 0 if 'a' in x['phases'] and np.isnan(x['ql_a']) else x['ql_a'], axis=1)
    load['ql_b'] = load.apply(lambda x: 0 if 'b' in x['phases'] and np.isnan(x['ql_b']) else x['ql_b'], axis=1)
    load['ql_c'] = load.apply(lambda x: 0 if 'c' in x['phases'] and np.isnan(x['ql_c']) else x['ql_c'], axis=1)

    # capacitor
    capacitor = pp_devices['shunt']
    capacitor_cols = {
        'bus': 'bus_id',
        'name': 'name',
        'q_a_mvar': 'qa',
        'q_b_mvar': 'qb',
        'q_c_mvar': 'qc',
        'vn_kv': 'v_ln_base',
        'phase': 'phases',
        'in_service': 'status',

    }
    capacitor = capacitor[capacitor_cols.keys()]
    capacitor = capacitor.rename(columns=capacitor_cols)
    capacitor['s_base'] = s_base
    capacitor['v_ln_base'] = capacitor['v_ln_base'] * 1000
    capacitor['qa'] = capacitor['qa'] * 1e6 / s_base
    capacitor['qb'] = capacitor['qb'] * 1e6 / s_base
    capacitor['qc'] = capacitor['qc'] * 1e6 / s_base
    capacitor['phases'] = capacitor['phases'].str.lower()
    capacitor['status'] = capacitor['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})

    capacitor['qa'] = capacitor.apply(lambda x: 0 if 'a' in x['phases'] and np.isnan(x['qa']) else x['qa'], axis=1)
    capacitor['qb'] = capacitor.apply(lambda x: 0 if 'b' in x['phases'] and np.isnan(x['qb']) else x['qb'], axis=1)
    capacitor['qc'] = capacitor.apply(lambda x: 0 if 'c' in x['phases'] and np.isnan(x['qc']) else x['qc'], axis=1)

    # line
    line = pp_devices['line']
    line_cols = {
        'name': 'name',
        'from_bus': 'from_bus_id',
        'to_bus': 'to_bus_id',
        'r_a_ohm_per_km_self': 'raa',
        'r_ab_ohm_per_km_mutual': 'rab',
        'r_ac_ohm_per_km_mutual': 'rac',
        'r_b_ohm_per_km_self': 'rbb',
        'r_bc_ohm_per_km_mutual': 'rbc',
        'r_c_ohm_per_km_self': 'rcc',
        'x_a_ohm_per_km_self': 'xaa',
        'x_ab_ohm_per_km_mutual': 'xab',
        'x_ac_ohm_per_km_mutual': 'xac',
        'x_b_ohm_per_km_self': 'xbb',
        'x_bc_ohm_per_km_mutual': 'xbc',
        'x_c_ohm_per_km_self': 'xcc',
        'in_service': 'status',
        # 'g_a_us_per_km_self': 'gaa',
        # 'g_ab_us_per_km_mutual': 'gab',
        # 'g_ac_us_per_km_mutual': 'gac',
        # 'g_b_us_per_km_self': 'gbb',
        # 'g_bc_us_per_km_mutual': 'gbc',
        # 'g_c_us_per_km_self': 'gcc',
        # 'b_a_us_per_km_self': 'baa',
        # 'b_ab_us_per_km_mutual': 'bab',
        # 'b_ac_us_per_km_mutual': 'bac',
        # 'b_b_us_per_km_self': 'bbb',
        # 'b_bc_us_per_km_mutual': 'bbc',
        # 'b_c_us_per_km_self': 'bcc',
        'vll_base_kv': 'v_ln_base',
        'phase': 'phases',
        'max_i_a_ka': 'pa_max',
        'max_i_b_ka': 'pb_max',
        'max_i_c_ka': 'pc_max',
    }
    line = line[line_cols.keys()]
    line = line.rename(columns=line_cols)
    line['type'] = 'line'
    line['status'] = line['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})
    line['s_base'] = s_base
    line['v_ln_base'] = line['v_ln_base'] * 1000
    line['z_base'] = line['v_ln_base'] ** 2 / s_base

    line['raa'] = line['raa'] / line['z_base']
    line['rab'] = line['rab'] / line['z_base']
    line['rac'] = line['rac'] / line['z_base']
    line['rbb'] = line['rbb'] / line['z_base']
    line['rbc'] = line['rbc'] / line['z_base']
    line['rcc'] = line['rcc'] / line['z_base']

    line['xaa'] = line['xaa'] / line['z_base']
    line['xab'] = line['xab'] / line['z_base']
    line['xac'] = line['xac'] / line['z_base']
    line['xbb'] = line['xbb'] / line['z_base']
    line['xbc'] = line['xbc'] / line['z_base']
    line['xcc'] = line['xcc'] / line['z_base']

    line['phases'] = line['phases'].str.lower()

    line['pa_max'] = (line['pa_max'] * 1e3) ** 2 * (line['raa'] * line['z_base']) / s_base
    line['pb_max'] = (line['pb_max'] * 1e3) ** 2 * (line['rbb'] * line['z_base']) / s_base
    line['pc_max'] = (line['pc_max'] * 1e3) ** 2 * (line['rcc'] * line['z_base']) / s_base

    # trafo
    trafo = pp_devices['trafo']
    trafo_cols = {
        'name': 'name',
        'hv_bus': 'from_bus_id',
        'lv_bus': 'to_bus_id',
        'in_service': 'status',
        'vl_base_sec_kv': 'v_ln_base',
        'phase': 'phases',
        'max_i_a_ka': 'pa_max',
        'max_i_b_ka': 'pb_max',
        'max_i_c_ka': 'pc_max',
    }
    trafo = trafo[trafo_cols.keys()]
    trafo = trafo.rename(columns=trafo_cols)
    trafo['type'] = 'transformer'
    trafo['status'] = trafo['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})
    trafo['s_base'] = s_base
    trafo['v_ln_base'] = trafo['v_ln_base'] * 1000
    trafo['z_base'] = trafo['v_ln_base'] ** 2 / s_base

    # TODO: assume no impedance in the transformer for now
    trafo['raa'] = 0
    trafo['rab'] = np.nan
    trafo['rac'] = np.nan
    trafo['rbb'] = 0
    trafo['rbc'] = np.nan
    trafo['rcc'] = 0

    trafo['xaa'] = 0
    trafo['xab'] = np.nan
    trafo['xac'] = np.nan
    trafo['xbb'] = 0
    trafo['xbc'] = np.nan
    trafo['xcc'] = 0

    trafo['phases'] = trafo['phases'].str.lower()

    trafo['pa_max'] = (trafo['pa_max'] * 1e3) ** 2 * (trafo['raa'] * trafo['z_base']) / s_base
    trafo['pb_max'] = (trafo['pb_max'] * 1e3) ** 2 * (trafo['rbb'] * trafo['z_base']) / s_base
    trafo['pc_max'] = (trafo['pc_max'] * 1e3) ** 2 * (trafo['rcc'] * trafo['z_base']) / s_base

    # regulator
    regulator = pp_devices['regulator']
    regulator_cols = {
        'name': 'name',
        'from_bus': 'from_bus_id',
        'to_bus': 'to_bus_id',
        'phase': 'phases',
        'tap_a': 'tap_a',
        'tap_b': 'tap_b',
        'tap_c': 'tap_c',
        'buck_pct': 'buck_pct',
        'boost_pct': 'boost_pct',
        'in_service': 'status',
    }
    regulator = regulator[regulator_cols.keys()]
    regulator = regulator.rename(columns=regulator_cols)
    regulator['type'] = 'regulator'
    regulator['status'] = regulator['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})
    regulator['phases'] = regulator['phases'].str.lower()

    # switch
    switch = pp_devices['switch']
    switch_cols = {
        'name': 'name',
        'from_bus': 'from_bus_id',
        'to_bus': 'to_bus_id',
        'in_service': 'status',
        'state': 'state',
        'phase': 'phases',
    }
    switch = switch[switch_cols.keys()]
    switch = switch.rename(columns=switch_cols)
    switch['type'] = 'switch'
    switch['status'] = switch['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})
    switch['state'] = switch['state'].str.upper().map(SWITCH_STATE)
    switch['phases'] = switch['phases'].str.lower()
    switch['s_base'] = s_base
    switch['v_ln_base'] = np.nan
    switch['z_base'] = switch['v_ln_base'] ** 2 / s_base

    switch['state_a'] = switch.apply(lambda x: x['state']['a'] if 'a' in x['phases'] else np.nan, axis=1)
    switch['state_b'] = switch.apply(lambda x: x['state']['b'] if 'b' in x['phases'] else np.nan, axis=1)
    switch['state_c'] = switch.apply(lambda x: x['state']['c'] if 'c' in x['phases'] else np.nan, axis=1)
    # TODO: assume no impedance in the switch for now
    switch['raa'] = 0
    switch['rab'] = np.nan
    switch['rac'] = np.nan
    switch['rbb'] = 0
    switch['rbc'] = np.nan
    switch['rcc'] = 0

    switch['xaa'] = 0
    switch['xab'] = np.nan
    switch['xac'] = np.nan
    switch['xbb'] = 0
    switch['xbc'] = np.nan
    switch['xcc'] = 0

    # pv
    pv = pp_devices['pv']
    pv_cols = {
        'bus': 'bus_id',
        'name': 'name',
        'vn_kv': 'v_ln_base',
        'phase': 'phases',
        'max_p_mw': 'p_max',
        'sn_mva': 's_max',
        'in_service': 'status',
    }
    pv = pv[pv_cols.keys()]
    pv = pv.rename(columns=pv_cols)
    pv['type'] = 'pv'
    pv['status'] = pv['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})
    pv['s_base'] = s_base
    pv['v_ln_base'] = pv['v_ln_base'] * 1000
    pv['p_max'] = pv['p_max'] * 1e6 / s_base
    pv['s_max'] = pv['s_max'] * 1e6 / s_base
    pv['phases'] = pv['phases'].str.lower()

    # TODO: assign the max power for each phase equally if the phase is in the phases
    pv['sa_max'] = pv.apply(lambda x: (x['s_max'] / len(x['phases'])) if 'a' in x['phases'] else 0, axis=1)
    pv['sb_max'] = pv.apply(lambda x: (x['s_max'] / len(x['phases'])) if 'b' in x['phases'] else 0, axis=1)
    pv['sc_max'] = pv.apply(lambda x: (x['s_max'] / len(x['phases'])) if 'c' in x['phases'] else 0, axis=1)
    pv['pa_max'] = pv.apply(lambda x: (x['p_max'] / len(x['phases'])) if 'a' in x['phases'] else 0, axis=1)
    pv['pb_max'] = pv.apply(lambda x: (x['p_max'] / len(x['phases'])) if 'b' in x['phases'] else 0, axis=1)
    pv['pc_max'] = pv.apply(lambda x: (x['p_max'] / len(x['phases'])) if 'c' in x['phases'] else 0, axis=1)
    # by default, assume reactive is same to active setting
    pv['qa_max'] = pv['pa_max']
    pv['qb_max'] = pv['pb_max']
    pv['qc_max'] = pv['pc_max']

    pv['sa_min'] = 0
    pv['sb_min'] = 0
    pv['sc_min'] = 0
    pv['pa_min'] = 0
    pv['pb_min'] = 0
    pv['pc_min'] = 0
    pv['qa_min'] = 0
    pv['qb_min'] = 0
    pv['qc_min'] = 0

    # bess
    bess = pp_devices['bess']
    bess_cols = {
        'bus': 'bus_id',
        'name': 'name',
        'soc_percent': 'soc_init',
        'max_e_mwh': 'capacity',
        'vn_kv': 'v_ln_base',
        'phase': 'phases',
        'max_charge_p_mw': 'p_charge_max',
        'max_discharge_p_mw': 'p_discharge_max',
        'sn_mva': 's_max',
        'min_soc_percent': 'soc_min',
        'max_soc_percent': 'soc_max',
        'charge_efficiency': 'charge_efficiency',
        'discharge_efficiency': 'discharge_efficiency',
        'in_service': 'status',
    }
    bess = bess[bess_cols.keys()]
    bess = bess.rename(columns=bess_cols)
    bess['type'] = 'bess'
    bess['status'] = bess['status'].map({True: 'CONNECTED', False: 'DISCONNECTED'})
    bess['s_base'] = s_base
    bess['v_ln_base'] = bess['v_ln_base'] * 1000
    bess['p_charge_max'] = bess['p_charge_max'] * 1e6 / s_base
    bess['p_discharge_max'] = bess['p_discharge_max'] * 1e6 / s_base
    bess['charge_efficiency'] = bess['charge_efficiency'] / 100
    bess['discharge_efficiency'] = bess['discharge_efficiency'] / 100
    bess['soc_init'] = bess['soc_init'] / 100
    bess['soc_min'] = bess['soc_min'] / 100
    bess['soc_max'] = bess['soc_max'] / 100
    bess['capacity'] = bess['capacity'] * 1e6 / s_base  # pu hour
    bess['phases'] = bess['phases'].str.lower()

    bess['capacity_a'] = bess.apply(lambda x: (x['capacity'] / len(x['phases'])) if 'a' in x['phases'] else 0, axis=1)
    bess['capacity_b'] = bess.apply(lambda x: (x['capacity'] / len(x['phases'])) if 'b' in x['phases'] else 0, axis=1)
    bess['capacity_c'] = bess.apply(lambda x: (x['capacity'] / len(x['phases'])) if 'c' in x['phases'] else 0, axis=1)

    bess['sa_max'] = bess.apply(lambda x: (x['s_max'] / len(x['phases'])) if 'a' in x['phases'] else 0, axis=1)
    bess['sb_max'] = bess.apply(lambda x: (x['s_max'] / len(x['phases'])) if 'b' in x['phases'] else 0, axis=1)
    bess['sc_max'] = bess.apply(lambda x: (x['s_max'] / len(x['phases'])) if 'c' in x['phases'] else 0, axis=1)

    bess['pa_charge_max'] = bess.apply(lambda x: (x['p_charge_max'] / len(x['phases'])) if 'a' in x['phases'] else 0,
                                       axis=1)
    bess['pb_charge_max'] = bess.apply(lambda x: (x['p_charge_max'] / len(x['phases'])) if 'b' in x['phases'] else 0,
                                       axis=1)
    bess['pc_charge_max'] = bess.apply(lambda x: (x['p_charge_max'] / len(x['phases'])) if 'c' in x['phases'] else 0,
                                       axis=1)

    bess['pa_discharge_max'] = bess.apply(
        lambda x: (x['p_discharge_max'] / len(x['phases'])) if 'a' in x['phases'] else 0, axis=1)
    bess['pb_discharge_max'] = bess.apply(
        lambda x: (x['p_discharge_max'] / len(x['phases'])) if 'b' in x['phases'] else 0, axis=1)
    bess['pc_discharge_max'] = bess.apply(
        lambda x: (x['p_discharge_max'] / len(x['phases'])) if 'c' in x['phases'] else 0, axis=1)

    # by default, assume reactive is same to active setting
    bess['qa_charge_max'] = bess['pa_charge_max']
    bess['qb_charge_max'] = bess['pb_charge_max']
    bess['qc_charge_max'] = bess['pc_charge_max']

    bess['qa_discharge_max'] = bess['pa_discharge_max']
    bess['qb_discharge_max'] = bess['pb_discharge_max']
    bess['qc_discharge_max'] = bess['pc_discharge_max']

    bess['soc_init_a'] = bess['soc_init']
    bess['soc_init_b'] = bess['soc_init']
    bess['soc_init_c'] = bess['soc_init']

    bess['soca_min'] = bess['soc_min']
    bess['socb_min'] = bess['soc_min']
    bess['socc_min'] = bess['soc_min']

    bess['soca_max'] = bess['soc_max']
    bess['socb_max'] = bess['soc_max']
    bess['socc_max'] = bess['soc_max']

    return bus, slack, load, capacitor, pv, bess, line, trafo, regulator, switch


def to_dfs(cyme_study):
    """
    Convert the devices to dataframes
    """
    bus, slack, load, capacitor, pv, bess, line, trafo, regulator, switch = _to_dfs(cyme_study)

    # concat slack, load into bus_data
    total_ids = bus['bus_id'].tolist()
    bus_phases = bus[['bus_id', 'phases']].set_index('bus_id')['phases'].to_dict()
    tmp = pd.concat([slack, load], ignore_index=True)
    tmp_ids = tmp['bus_id'].tolist()
    tmp_bus = bus[~bus['bus_id'].isin(tmp_ids)]
    bus = pd.concat([tmp_bus, tmp], ignore_index=True)
    bus['phases'] = bus['bus_id'].map(bus_phases)
    bus.sort_values(by="bus_id", key=lambda column: column.map(lambda e: total_ids.index(e)), inplace=True)
    bus['bus_type'] = bus['bus_type'].fillna('PQ')

    bus['pl_a'] = bus.apply(lambda x: 0 if 'a' in x['phases'] and np.isnan(x['pl_a']) else x['pl_a'], axis=1)
    bus['pl_b'] = bus.apply(lambda x: 0 if 'b' in x['phases'] and np.isnan(x['pl_b']) else x['pl_b'], axis=1)
    bus['pl_c'] = bus.apply(lambda x: 0 if 'c' in x['phases'] and np.isnan(x['pl_c']) else x['pl_c'], axis=1)
    bus['ql_a'] = bus.apply(lambda x: 0 if 'a' in x['phases'] and np.isnan(x['ql_a']) else x['ql_a'], axis=1)
    bus['ql_b'] = bus.apply(lambda x: 0 if 'b' in x['phases'] and np.isnan(x['ql_b']) else x['ql_b'], axis=1)
    bus['ql_c'] = bus.apply(lambda x: 0 if 'c' in x['phases'] and np.isnan(x['ql_c']) else x['ql_c'], axis=1)

    # concat line, trafo, switch into branch_data
    branch = pd.concat([line, trafo, switch], ignore_index=True)

    bus['bus_id'] = bus['bus_id'].astype(str)
    branch['name'] = branch['name'].astype(str)
    branch['from_bus_id'] = branch['from_bus_id'].astype(str)
    branch['to_bus_id'] = branch['to_bus_id'].astype(str)
    regulator['name'] = regulator['name'].astype(str)
    regulator['from_bus_id'] = regulator['from_bus_id'].astype(str)
    regulator['to_bus_id'] = regulator['to_bus_id'].astype(str)
    capacitor['bus_id'] = capacitor['bus_id'].astype(str)
    capacitor['name'] = capacitor['name'].astype(str)
    pv['bus_id'] = pv['bus_id'].astype(str)
    pv['name'] = pv['name'].astype(str)
    bess['bus_id'] = bess['bus_id'].astype(str)
    bess['name'] = bess['name'].astype(str)

    return bus, branch, regulator, capacitor, pv, bess


def to_csv(cyme_study, folder_path):
    """
    Convert the devices to csv files
    """
    bus, branch, regulator, capacitor, pv, bess = to_dfs(cyme_study)

    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    bus.to_csv(os.path.join(folder_path, 'bus_data.csv'), index=False)
    branch.to_csv(os.path.join(folder_path, 'branch_data.csv'), index=False)
    regulator.to_csv(os.path.join(folder_path, 'reg_data.csv'), index=False)
    capacitor.to_csv(os.path.join(folder_path, 'cap_data.csv'), index=False)
    pv.to_csv(os.path.join(folder_path, 'gen_data.csv'), index=False)
    bess.to_csv(os.path.join(folder_path, 'bess_data.csv'), index=False)

    return bus, branch, regulator, capacitor, pv, bess


if __name__ == "__main__":
    import sys
    import os

    # Add the parent directory to the Python path
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from ezcyme import EzCyme

    cyme = EzCyme(r'F:\DERMS\IEEE_123_node_test_feeder_ori_copy_open_2_per_phase.sxst')
    pp_devices = convert_devices(cyme)
    bus, branch, regulator, capacitor, pv, bess = to_csv(cyme, r'F:\DERMS\cyme_model_export\per_phase')
