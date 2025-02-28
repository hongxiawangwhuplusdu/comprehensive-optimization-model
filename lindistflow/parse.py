import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


BUS_TYPES = {
    "SWING": "SWING",
    "PQ": "PQ",
    "PV": "PV",
}
BRANCH_TYPES = {
    "LINE": "LINE",
    "TRANSFORMER": "TRANSFORMER",
    "SWITCH": "SWITCH",
}

DEVICE_STATUS = {
    "DISCONNECTED": "DISCONNECTED",
    "CONNECTED": "CONNECTED",
}

SWITCH_STATE = {
    "CLOSE": 1,
    "OPEN": 0,
}

CAP_STATUS = {
    "DISCONNECTED": 0,
    "CONNECTED": 1,
}

def parse_data(
        bus_data, 
        branch_data, 
        cap_data=None, 
        gen_data=None, 
        reg_data=None, 
        bess_data=None, 
        load_profiles=None, 
        gen_profiles=None, 
        s_base=1000000):
    """
    Parse data from input files to a format that is easy to use for OPF.

    Parameters
    ----------
    bus_data : pd.DataFrame
        Bus data.

        - bus_id
        - v_ln_base
        - phases
        - s_base
        - name
        - bus_type
        - pl_a
        - pl_b
        - pl_c
        - ql_a
        - ql_b
        - ql_c
        
    branch_data : pd.DataFrame
        Branch data including line, transformer, switch.

        - name
        - from_bus_id
        - to_bus_id
        - raa
        - rab
        - rac
        - rbb
        - rbc
        - rcc
        - xaa
        - xab
        - xac
        - xbb
        - xbc
        - xcc
        - status
        - v_ln_base
        - phases
        - pa_max
        - pb_max
        - pc_max
        - type
        - s_base
        - z_base

    cap_data : pd.DataFrame, optional, default is None
        Capacitor data.

        - bus_id
        - name
        - qa
        - qb
        - qc
        - v_ln_base
        - phases
        - status
        - s_base

    gen_data : pd.DataFrame, optional, default is None
        Generator data including Photovoltaic (PV).

        - bus_id
        - name
        - v_ln_base
        - phases
        - p_max
        - s_max
        - status
        - type
        - s_base
        - sa_max
        - sb_max
        - sc_max
        - pa_max
        - pb_max
        - pc_max
        - qa_max
        - qb_max
        - qc_max
        - sa_min
        - sb_min
        - sc_min
        - pa_min
        - pb_min
        - pc_min
        - qa_min
        - qb_min
        - qc_min

    reg_data : pd.DataFrame, optional, default is None
        Regulator data.

        - name
        - from_bus_id
        - to_bus_id
        - phases
        - tap_a
        - tap_b
        - tap_c
        - status

    bess_data : pd.DataFrame, optional, default is None
        Battery energy storage system (BESS) data.

        - bus_id
        - name
        - soc_init
        - capacity
        - v_ln_base
        - phases
        - p_charge_max
        - p_discharge_max
        - s_max
        - soc_min
        - soc_max
        - charge_efficiency
        - discharge_efficiency
        - status
        - type
        - s_base
        - capacity_a
        - capacity_b
        - capacity_c
        - sa_max
        - sb_max
        - sc_max
        - pa_charge_max
        - pb_charge_max
        - pc_charge_max
        - pa_discharge_max
        - pb_discharge_max
        - pc_discharge_max
        - qa_charge_max
        - qb_charge_max
        - qc_charge_max
        - qa_discharge_max
        - qb_discharge_max
        - qc_discharge_max
        - soc_init_a
        - soc_init_b
        - soc_init_c
        - soca_min
        - socb_min
        - socc_min
        - soca_max
        - socb_max
        - socc_max

    load_profiles : pd.DataFrame, optional, default is None
        Load profiles including timeseries data for the load data in `bus_data`.

        - bus_id
        - name
        - TIMEINTERVAL
        - YEAR
        - MONTH
        - DAY
        - UNIT
        - PHASE
        - VALUES_H0
        - VALUES_H1
        - VALUES_H2
        - VALUES_H3
        - VALUES_H4
        - VALUES_H5
        - VALUES_H6
        - VALUES_H7
        - VALUES_H8
        - VALUES_H9
        - VALUES_H10
        - VALUES_H11
        - VALUES_H12
        - VALUES_H13
        - VALUES_H14
        - VALUES_H15
        - VALUES_H16
        - VALUES_H17
        - VALUES_H18
        - VALUES_H19
        - VALUES_H20
        - VALUES_H21
        - VALUES_H22
        - VALUES_H23

    gen_profiles : pd.DataFrame, optional, default is None
        Generator profiles including timeseries data for the generator data in `gen_data`.

        - bus_id
        - name
        - hour
        - p_max
        - phases
        - pa_max
        - pb_max
        - pc_max
        - sa_max
        - sb_max
        - sc_max

    s_base : float, optional, default is 1000000 (1 MVA)
        System base power.

    Returns
    -------
    tuple
        A tuple containing the following:

        - slack_bus (dict): Slack bus data.
        - load_buses (list): List of load buses data.
        - gen_buses (list): List of generator buses data.
        - cap_buses (list): List of capacitor buses data.
        - lines (list): List of line data.
        - transformers (list): List of transformer data.
        - switches (list): List of switch data.
        - regulators (list): List of regulator data.
        - bess_buses (list): List of BESS buses data.
        - load_profiles (dict): Load profiles data.
        - gen_profiles (dict): Generator profiles data.
    """

    # parse bus data
    bus_data["bus_id"] = bus_data["bus_id"].astype(str)
    if bus_data["bus_id"].duplicated().any():
        logger.warning("Duplicate bus ids found. Duplicates will be removed.")
    bus_ids = bus_data["bus_id"].unique().tolist()
    # slack bus only one, to dict
    slack_bus = bus_data[bus_data["bus_type"].str.upper() == BUS_TYPES["SWING"]]
    assert len(slack_bus) == 1, "There must be exactly one slack bus"
    slack_bus_cols = [
        "bus_id",
        "v_min",
        "v_max",
        "phases",
    ]
    slack_bus_extra_cols = [
        "pl_a",
        "pl_b",
        "pl_c",
        "ql_a",
        "ql_b",
        "ql_c",
    ]
    for col in slack_bus_extra_cols:
        if col not in slack_bus.columns:
            slack_bus[col] = 0
    slack_bus = slack_bus.iloc[0][slack_bus_cols + slack_bus_extra_cols].to_dict()
    # PQ buses, to list of dicts
    load_bus_cols = [
        "bus_id",
        "pl_a",
        "pl_b",
        "pl_c",
        "ql_a",
        "ql_b",
        "ql_c",
        "v_min",
        "v_max",
        "phases",
    ]
    load_buses = bus_data[bus_data["bus_type"].str.upper() == BUS_TYPES["PQ"]]
    load_buses = load_buses[load_bus_cols].to_dict(orient="records")

    # parse load profiles data
    if isinstance(load_profiles, pd.DataFrame):
        load_profiles_dict = {}
        load_profiles.columns = load_profiles.columns.str.strip().str.lower()
        load_profiles['bus_id'] = load_profiles['bus_id'].astype(str)
        hr_values_cols = load_profiles.columns[load_profiles.columns.str.contains('values_h')].tolist()
        time = [int(col.split('_')[1][1:]) for col in hr_values_cols]
        if 'pl_a' not in load_profiles.columns:
            units = load_profiles['unit'].str.strip().str.lower().unique().tolist()
            for unit in ['kwkvar_kw', 'kwkvar_kvar']:
                assert unit in units, f"Unknown unit: {unit}"
            value_cols = load_profiles.columns[load_profiles.columns.str.contains('values')]
            for col in value_cols:
                load_profiles[col.lower()+"_pu"] = load_profiles[col] * 1000 / 1000000 # convert to pu, default base 1MW
        # pick the '2023-09-20' hourly data
        load_profiles = load_profiles[(load_profiles['year'].astype(str) == "2023") & (load_profiles['month'].str.strip().str.lower() == "september") & (load_profiles['day'].astype(str) == "20")]
        # convert to dict with {id: {hour: {'pl_a': , 'pl_b': , 'pl_c'}}}
        load_bus_ids = load_profiles['bus_id'].astype(str).unique().tolist()
        for bus_id in load_bus_ids:
            load_profiles_dict[bus_id] = {}
            for p in ['a', 'b', 'c']:
                p_phase_values = load_profiles.loc[(load_profiles['bus_id'] == bus_id) & (load_profiles['unit'].str.lower().str.strip() == 'kwkvar_kw') & (load_profiles['phase'].str.lower().str.strip() == p)].to_dict('records')
                q_phase_values = load_profiles.loc[(load_profiles['bus_id'] == bus_id) & (load_profiles['unit'].str.lower().str.strip() == 'kwkvar_kvar') & (load_profiles['phase'].str.lower().str.strip() == p)].to_dict('records')
                assert len(p_phase_values) <= 1, f"Ambiguous phase {p} values for bus {bus_id} at time {t}"
                assert len(q_phase_values) <= 1, f"Ambiguous phase {p} values for bus {bus_id} at time {t}"
                load_profiles_dict[bus_id][p] = {}
                if len(p_phase_values) == 1:
                    for t in time:
                        load_profiles_dict[bus_id][p][t] = {f'pl_{p}': p_phase_values[0].get(f'values_h{t}_pu', 0), f'ql_{p}': q_phase_values[0].get(f'values_h{t}_pu', 0)}
                else:
                    for t in time:
                        load_profiles_dict[bus_id][p][t] = {f'pl_{p}': 0, f'ql_{p}': 0}
    else:
        load_profiles_dict = None

    # parse gen data
    if isinstance(gen_data, pd.DataFrame):
        gen_data["bus_id"] = gen_data["bus_id"].astype(str)
        if 'status' in gen_data.columns:
            gen_data['status'] = gen_data['status'].astype(str)
            gen_data = gen_data[gen_data['status'].str.upper() != DEVICE_STATUS["DISCONNECTED"]]
        gen_bus_ids = gen_data["bus_id"].unique().tolist()
        if not all(gen_bus in bus_ids for gen_bus in gen_bus_ids):
            logger.warning("Some gen buses are not in bus ids, they will be ignored")
            gen_bus_ids = [gen_bus for gen_bus in gen_bus_ids if gen_bus in bus_ids]
        gen_data = gen_data[gen_data["bus_id"].isin(gen_bus_ids)]
        gen_bus_cols = [
            "bus_id",
            "phases",
            "sa_max",
            "sb_max",
            "sc_max",
            "qa_min",
            "qb_min",
            "qc_min",
            "qa_max",
            "qb_max",
            "qc_max",
        ]
        gen_buses = gen_data[gen_bus_cols].to_dict(orient="records")
    else:
        gen_buses = []

    # parse gen profiles data
    gen_profiles_dict = {}
    if isinstance(gen_profiles, pd.DataFrame):
        gen_profiles.columns = gen_profiles.columns.str.strip().str.lower()
        gen_profiles['bus_id'] = gen_profiles['bus_id'].astype(str)
        gen_profiles = gen_profiles.groupby(['bus_id', 'name', 'hour', 'phases', "unit", "type"]).mean().reset_index()
        gen_bus_ids = gen_profiles['bus_id'].astype(str).unique().tolist()
        time = sorted(gen_profiles['hour'].astype(int).unique().tolist())
        gen_profiles['qa_max'] = (gen_profiles['sa_max'] ** 2 - gen_profiles['pa_max'] ** 2) ** 0.5
        gen_profiles['qb_max'] = (gen_profiles['sb_max'] ** 2 - gen_profiles['pb_max'] ** 2) ** 0.5
        gen_profiles['qc_max'] = (gen_profiles['sc_max'] ** 2 - gen_profiles['pc_max'] ** 2) ** 0.5
        
        if 'unit' in gen_profiles.columns and gen_profiles['unit'].str.strip().str.lower().unique().tolist()[0] == 'kva':
            gen_profiles['pa_max'] = gen_profiles['pa_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['pb_max'] = gen_profiles['pb_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['pc_max'] = gen_profiles['pc_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['qa_max'] = gen_profiles['qa_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['qb_max'] = gen_profiles['qb_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['qc_max'] = gen_profiles['qc_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['sa_max'] = gen_profiles['sa_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['sb_max'] = gen_profiles['sb_max'] * 1000 / s_base # convert to pu, default base 1MW
            gen_profiles['sc_max'] = gen_profiles['sc_max'] * 1000 / s_base # convert to pu, default base 1MW

        for _, row in gen_profiles.iterrows():
            bus_id = row['bus_id']
            phase = row['phases']
            time = row['hour']

            if bus_id not in gen_profiles_dict:
                gen_profiles_dict[bus_id] = {}
            for p in phase:
                if p not in gen_profiles_dict[bus_id]:
                    gen_profiles_dict[bus_id][p] = {}
                if time not in gen_profiles_dict[bus_id][p]:
                    gen_profiles_dict[bus_id][p][time] = {}
                gen_profiles_dict[bus_id][p][time] = {
                    'pa_max': row['pa_max'],
                    'pb_max': row['pb_max'],
                    'pc_max': row['pc_max'],
                    'sa_max': row['sa_max'],
                    'sb_max': row['sb_max'],
                    'sc_max': row['sc_max']
                }

    # parse cap data
    if isinstance(cap_data, pd.DataFrame):
        cap_data["bus_id"] = cap_data["bus_id"].astype(str)
        # if 'status' in cap_data.columns:
        #     cap_data['status'] = cap_data['status'].astype(str)
        #     cap_data = cap_data[cap_data['status'].str.upper() != DEVICE_STATUS["DISCONNECTED"]]
        cap_bus_ids = cap_data["bus_id"].unique().tolist()
        if not all(cap_bus in bus_ids for cap_bus in cap_bus_ids):
            logger.warning("Some cap buses are not in bus ids, they will be ignored")
            cap_bus_ids = [cap_bus for cap_bus in cap_bus_ids if cap_bus in bus_ids]
        cap_data = cap_data[cap_data["bus_id"].isin(cap_bus_ids)]
        cap_bus_cols = ["bus_id", "qa", "qb", "qc", "status", "phases"]
        cap_buses = cap_data[cap_bus_cols].to_dict(orient="records")
        for bus in cap_buses:
            bus['status'] = CAP_STATUS[bus['status']]
    else:
        cap_buses = []
    


    
    # parse branch data
    branch_data["from_bus_id"] = branch_data["from_bus_id"].astype(str)
    branch_data["to_bus_id"] = branch_data["to_bus_id"].astype(str)
    if 'status' in branch_data.columns:
        branch_data['status'] = branch_data['status'].astype(str)
        branch_data = branch_data[branch_data['status'].str.upper() != DEVICE_STATUS["DISCONNECTED"]]
    if "name" not in branch_data.columns:
        branch_data["name"] = (
            branch_data["from_bus_id"].astype(str)
            + "-"
            + branch_data["to_bus_id"].astype(str)
            + "_line"
        )
    branch_ft_bus_ids = set(
        branch_data["from_bus_id"].astype(str).unique().tolist() + branch_data["to_bus_id"].astype(str).unique().tolist()
    )
    assert all(
        bus_id in bus_ids for bus_id in branch_ft_bus_ids
    ), "All branch from and to buses should be in bus ids"
    line_data = branch_data[branch_data["type"].str.upper() == BRANCH_TYPES["LINE"]]
    line_cols = [
        "name",
        "from_bus_id",
        "to_bus_id",
        "raa",
        "rab",
        "rac",
        "rbb",
        "rbc",
        "rcc",
        "xaa",
        "xab",
        "xac",
        "xbb",
        "xbc",
        "xcc",
        "s_base",
        "v_ln_base",
        "z_base",
        "phases",
        "pa_max",
        "pb_max",
        "pc_max",
    ]
    lines = line_data[line_cols].to_dict(orient="records")
    transformer_data = branch_data[
        branch_data["type"].str.upper() == BRANCH_TYPES["TRANSFORMER"]
    ]
    transformer_cols = [
        "name",
        "from_bus_id",
        "to_bus_id",
        "raa",
        "rab",
        "rac",
        "rbb",
        "rbc",
        "rcc",
        "xaa",
        "xab",
        "xac",
        "xbb",
        "xbc",
        "xcc",
        "s_base",
        "v_ln_base",
        "z_base",
        "phases",
        "pa_max",
        "pb_max",
        "pc_max",
    ]
    transformers = transformer_data[transformer_cols].to_dict(orient="records")
    switch_data = branch_data[branch_data["type"].str.upper() == BRANCH_TYPES["SWITCH"]].copy()
    switch_cols = [
        "name",
        "from_bus_id",
        "to_bus_id",
        "raa",
        "rab",
        "rac",
        "rbb",
        "rbc",
        "rcc",
        "xaa",
        "xab",
        "xac",
        "xbb",
        "xbc",
        "xcc",
        "state_a",
        "state_b",
        "state_c",
        "s_base",
        "v_ln_base",
        "z_base",
        "phases",
        "pa_max",
        "pb_max",
        "pc_max",
    ]
    switch_data['state_a'] = switch_data['state_a'].str.upper().map(SWITCH_STATE)
    switch_data['state_b'] = switch_data['state_b'].str.upper().map(SWITCH_STATE)
    switch_data['state_c'] = switch_data['state_c'].str.upper().map(SWITCH_STATE)
    switches = switch_data[switch_cols].to_dict(orient="records")

    # parse reg data
    if isinstance(reg_data, pd.DataFrame):
        reg_data["from_bus_id"] = reg_data["from_bus_id"].astype(str)
        reg_data["to_bus_id"] = reg_data["to_bus_id"].astype(str)
        if 'status' in reg_data.columns:
            reg_data['status'] = reg_data['status'].astype(str)
            reg_data = reg_data[reg_data['status'].str.upper() != DEVICE_STATUS["DISCONNECTED"]]
        if "name" not in reg_data.columns:
            reg_data["name"] = (
            reg_data["from_bus_id"].astype(str) + "-" + reg_data["to_bus_id"].astype(str) + "_reg"
        )
        reg_bus_ids = set(
            reg_data["from_bus_id"].unique().tolist() + reg_data["to_bus_id"].unique().tolist()
        )
        assert all(
            reg_bus in bus_ids for reg_bus in reg_bus_ids
        ), "All reg buses should be in bus ids"

        # actual_ratio = base_ratio * (1 + (tap_position * step_size)), where in general, base_ratio is 1 and step_size is 0.00625
        if "tap_a" not in reg_data.columns:
            reg_data["tap_a"] = 0
        if "tap_b" not in reg_data.columns:
            reg_data["tap_b"] = 0
        if "tap_c" not in reg_data.columns:
            reg_data["tap_c"] = 0
        if "buck_pct" not in reg_data.columns:
            reg_data["buck_pct"] = 10
        if "boost_pct" not in reg_data.columns:
            reg_data["boost_pct"] = 10
        reg_data["tap_min"] = (reg_data["buck_pct"] / 100 / 0.00625) * -1
        reg_data["tap_max"] = reg_data["boost_pct"] / 100 / 0.00625

        reg_cols = ["name", "from_bus_id", "to_bus_id", "tap_a", "tap_b", "tap_c", "tap_min", "tap_max", "phases"]
        regulators = reg_data[reg_cols].to_dict(orient="records")
    else:
        regulators = []

    # parse bess data
    if bess_data is not None:
        bess_data["bus_id"] = bess_data["bus_id"].astype(str)
        if 'status' in bess_data.columns:
            bess_data['status'] = bess_data['status'].astype(str)
            bess_data = bess_data[bess_data['status'].str.upper() != DEVICE_STATUS["DISCONNECTED"]]
        bess_bus_ids = bess_data["bus_id"].unique().tolist()
        assert all(
            bess_bus in bus_ids for bess_bus in bess_bus_ids
        ), "All bess buses should be in bus ids"
        bess_cols = [
            "bus_id",
            "soc_init",
            "capacity_a",
            "capacity_b",
            "capacity_c",
            "pa_charge_max",
            "pb_charge_max",
            "pc_charge_max",
            "pa_discharge_max",
            "pb_discharge_max",
            "pc_discharge_max",
            "qa_charge_max",
            "qb_charge_max",
            "qc_charge_max",
            "qa_discharge_max",
            "qb_discharge_max",
            "qc_discharge_max",
            "sa_max",
            "sb_max",
            "sc_max",
            "phases",
        ]
        bess_soc_lower_bound_cols = ["soca_min", "socb_min", "socc_min"]
        for col in bess_soc_lower_bound_cols:
            if col not in bess_data.columns:
                bess_data[col] = 0.1
        bess_soc_upper_bound_cols = ["soca_max", "socb_max", "socc_max"]
        for col in bess_soc_upper_bound_cols:
            if col not in bess_data.columns:
                bess_data[col] = 0.9
        bess_charge_discharge_efficiency_cols = [
            "charge_efficiency",
            "discharge_efficiency",
        ]
        for col in bess_charge_discharge_efficiency_cols:
            if col not in bess_data.columns:
                bess_data[col] = 0.9
        bess_cols = (
            bess_cols
            + bess_soc_lower_bound_cols
            + bess_soc_upper_bound_cols
            + bess_charge_discharge_efficiency_cols
        )
        bess_buses = bess_data[bess_cols].to_dict(orient="records")
    else:
        bess_buses = []

    return (
        slack_bus,
        load_buses,
        gen_buses,
        cap_buses,
        lines,
        transformers,
        switches,
        regulators,
        bess_buses,
        load_profiles_dict,
        gen_profiles_dict,
    )