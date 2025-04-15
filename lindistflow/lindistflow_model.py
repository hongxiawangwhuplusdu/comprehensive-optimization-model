import numpy as np
import pyomo.environ as pyo
from pyomo.core import *
from pyomo.gdp import *
import networkx as nx
import math
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def lindistflow_3_phase_model(
    slack_bus,
    load_buses,
    lines,
    gen_buses=None,
    transformers=None,
    switches=None,
    regulators=None,
    cap_buses=None,
    bess_buses=None,
    time=None,
    time_dict_base2reg=None,
    time_dict_base2switch=None,
    time_dict_base2cap=None,
    time_dict_base2QV=None,
    grid_unit_price_profiles=None,
    load_profiles=None,
    gen_profiles=None,
    extra_gen_profiles=None,
    gen_pq_bounds_ratio=0.8,
    s_base=1000000,
    time_interval='hour',
    linearize=True,
    if_opt_Q=False,
    if_opt_reg_tap=False,
    if_opt_switch_state=False,
    if_opt_cap_state=False,
    if_opt_QV_curve=False,
    plot_network=False,
    obj_weights={},
    mutable=True,
):
    """
    Creates a Pyomo model for a multi-phase distribution network with load, generation, capacitor, and battery buses.

    Parameters
    ----------
    slack_bus : dict
        Containing the slack bus information.

        - 'bus_id' (str): The identifier of the bus.
        - 'phases' (str): Phases of the bus (e.g. 'a', 'b', 'c', or combinations like 'ab', 'bc', 'ca', or 'abc').

    load_buses : list of dict
        Containing the bus load information.

        - 'bus_id' (str): Identifier of the bus.
        - 'phases' (str): Phases present at the bus.
        - 'pl_a' (float | np.nan, optional): Real power in per unit for phase 'a'. Use `np.nan` if this phase is not present.
        - 'ql_a' (float | np.nan, optional): Reactive power in per unit for phase 'a'. Use `np.nan` if not present.
        - 'pl_b' (float | np.nan, optional): Real power for phase 'b'.
        - 'ql_b' (float | np.nan, optional): Reactive power for phase 'b'.
        - 'pl_c' (float | np.nan, optional): Real power for phase 'c'.
        - 'ql_c' (float | np.nan, optional): Reactive power for phase 'c'.
        - 'pl_a_profiles' (dict, optional): Real power profile for phase 'a' at each time step for multi-period optimization (keys represent time intervals, e.g., {0: xxx, 1: xxx, ..., 23: xxx} hourly).
        - 'ql_a_profiles' (dict, optional): Reactive power profile for phase 'a' at each time step.
        - 'pl_b_profiles' (dict, optional): Real power profile for phase 'b'.
        - 'ql_b_profiles' (dict, optional): Reactive power profile for phase 'b'.
        - 'pl_c_profiles' (dict, optional): Real power profile for phase 'c'.
        - 'ql_c_profiles' (dict, optional): Reactive power profile for phase 'c'.
        - 'name' (str, optional): The name of the load.

    lines : list of dict
        Containing the line information.

        - 'from_bus_id' (str): Identifier of the from-bus.
        - 'to_bus_id' (str): Identifier of the to-bus.
        - 'phases' (str): Phases present on the line.
        - 'raa' (float | np.nan): Self-resistance for phase 'a'. Use `np.nan` if phase is not present.
        - 'rab' (float | np.nan): Mutual resistance between phase 'a' and 'b'.
        - 'rac' (float | np.nan): Mutual resistance between phase 'a' and 'c'.
        - 'rbb' (float | np.nan): Self-resistance for phase 'b'.
        - 'rbc' (float | np.nan): Mutual resistance between phase 'b' and 'c'.
        - 'rcc' (float | np.nan): Self-resistance for phase 'c'.
        - 'xaa' (float | np.nan): Self-reactance for phase 'a'.
        - 'xab' (float | np.nan): Mutual reactance between phase 'a' and 'b'.
        - 'xac' (float | np.nan): Mutual reactance between phase 'a' and 'c'.
        - 'xbb' (float | np.nan): Self-reactance for phase 'b'.
        - 'xbc' (float | np.nan): Mutual reactance between phase 'b' and 'c'.
        - 'xcc' (float | np.nan): Self-reactance for phase 'c'.
        - 'name' (str, optional): The name of the line.
        - 'pa_max' (float | np.nan, optional): Maximum real power for phase 'a' (used for line thermal rating constraint, not yet implemented).
        - 'pb_max' (float | np.nan, optional): Maximum real power for phase 'b'.
        - 'pc_max' (float | np.nan, optional): Maximum real power for phase 'c'.

    gen_buses : list of dict, optional, default is None
        Containing the generator information, used for optimization (decision variables). If not specified, no generator will be considered.

        - 'bus_id' (str): Identifier of the bus.
        - 'phases' (str): Phases at the generator bus.
        - 'pa_max' (float | np.nan, optional): Maximum real power for phase 'a'. Use `np.nan` if not present.
        - 'pb_max' (float | np.nan, optional): Maximum real power for phase 'b'.
        - 'pc_max' (float | np.nan, optional): Maximum real power for phase 'c'.
        - 'qa_max' (float | np.nan, optional): Maximum reactive power for phase 'a'.
        - 'qb_max' (float | np.nan, optional): Maximum reactive power for phase 'b'.
        - 'qc_max' (float | np.nan, optional): Maximum reactive power for phase 'c'.
        - 'sa_max' (float | np.nan, optional): Maximum apparent power for phase 'a'.
        - 'sb_max' (float | np.nan, optional): Maximum apparent power for phase 'b'.
        - 'sc_max' (float | np.nan, optional): Maximum apparent power for phase 'c'.
        - 'pa_max_profiles' (dict, optional): Real power profile for phase 'a' at each time step.
        - 'pb_max_profiles' (dict, optional): Real power profile for phase 'b'.
        - 'pc_max_profiles' (dict, optional): Real power profile for phase 'c'.
        - 'qa_max_profiles' (dict, optional): Reactive power profile for phase 'a'.
        - 'qb_max_profiles' (dict, optional): Reactive power profile for phase 'b'.
        - 'qc_max_profiles' (dict, optional): Reactive power profile for phase 'c'.
        - 'name' (str, optional): The name of the generator.

    transformers : list of dict, optional, default is None
        Containing transformer information. Currently, transformers are modeled similarly to lines.

    switches : list of dict, optional, default is None
        Containing switch information. Switches are currently modeled similarly to lines.

    regulators : list of dict, optional, default is None
        Containing regulator information.

        - 'from_bus_id' (str): Identifier of the from-bus.
        - 'to_bus_id' (str): Identifier of the to-bus.
        - 'phases' (str): Phases at the regulator.
        - 'ratio_a' (float | np.nan): Tap ratio for phase 'a'.
        - 'ratio_b' (float | np.nan): Tap ratio for phase 'b'.
        - 'ratio_c' (float | np.nan): Tap ratio for phase 'c'.
        - 'name' (str, optional): The name of the regulator.

    cap_buses : list of dict, optional, default is None
        Containing capacitor information.

        - 'bus_id' (str): Identifier of the bus.
        - 'phases' (str): Phases present at the bus.
        - 'qa' (float | np.nan): Reactive power for phase 'a', modeled as negative reactive load.
        - 'qb' (float | np.nan): Reactive power for phase 'b'.
        - 'qc' (float | np.nan): Reactive power for phase 'c'.
        - 'name' (str, optional): The name of the capacitor.

    bess_buses : list of dict, optional, default is None
        Containing Battery Energy Storage System (BESS) information, used for optimization (decision variables).

        - 'bus_id' (str): Identifier of the bus.
        - 'phases' (str): Phases at the BESS bus.
        - 'soc_init' (float | np.nan): Initial state of charge for the BESS.
        - 'capacity_a' (float | np.nan): Capacity for phase 'a'.
        - 'capacity_b' (float | np.nan): Capacity for phase 'b'.
        - 'capacity_c' (float | np.nan): Capacity for phase 'c'.
        - 'pa_charge_max' (float | np.nan): Maximum real charging power for phase 'a'.
        - 'pb_charge_max' (float | np.nan): Maximum real charging power for phase 'b'.
        - 'pc_charge_max' (float | np.nan): Maximum real charging power for phase 'c'.
        - 'pa_discharge_max' (float | np.nan): Maximum real discharging power for phase 'a'.
        - 'pb_discharge_max' (float | np.nan): Maximum real discharging power for phase 'b'.
        - 'pc_discharge_max' (float | np.nan): Maximum real discharging power for phase 'c'.
        - 'charge_efficiency' (float, optional): Charging efficiency (default is 1.0).
        - 'discharge_efficiency' (float, optional): Discharging efficiency (default is 1.0).
        - 'soca_min' (float, optional): Minimum state of charge for phase 'a' (default is 0.2).
        - 'socb_min' (float, optional): Minimum state of charge for phase 'b' (default is 0.2).
        - 'socc_min' (float, optional): Minimum state of charge for phase 'c' (default is 0.2).
        - 'soca_max' (float, optional): Maximum state of charge for phase 'a' (default is 1.0).
        - 'socb_max' (float, optional): Maximum state of charge for phase 'b' (default is 1.0).
        - 'socc_max' (float, optional): Maximum state of charge for phase 'c' (default is 1.0).

    time : list, optional, default is None
        Containing the time intervals for period optimization. If specified, the corresponding profiles will be used.

    time_dict_base2reg : dict, optional, default is None
        Containing the time intervals for period optimization. If specified, the corresponding profiles will be used.

    grid_unit_price_profiles : dict, optional, default is None
        Containing the grid unit price (LMP) at different time intervals for period optimization.

    gen_pq_bounds_ratio : float, optional, default is 0.8
        The ratio of the maximum reactive power to the maximum real power for the generators.

    s_base : float, optional, default is 1000000
        The base power for the system (in MVA).

    time_interval : str, optional, default is 'hour'
        The time interval for the data, e.g., 'hour', 'quarter', 'fifteen_minute'. This is used for documentation purposes only.

    linearize : bool, optional, default is True
        If True, the model will be linearized based on multi-phase lindistflow model.

    plot_network : bool, optional, default is False
        If True, plots the distribution network. (Not yet implemented.)

    extra_gen_profiles : dict of dict of dict, optional, default is None (provided as a hack to include extra generation output by users)

        - bus_id
            - phase
                - hour
                    - p
                    - q

    Returns
    -------
    Pyomo model
        A Pyomo model representing the multi-phase distribution network.
    """
    slack = [(slack_bus["bus_id"], phase) for phase in slack_bus["phases"]]

    if gen_buses is None:
        gen_buses = []

    if cap_buses is None:
        cap_buses = []

    if bess_buses is None:
        bess_buses = []

    if transformers is None:
        transformers = []
    
    if switches is None:
        switches = []

    if regulators is None:
        regulators = []

    if time is None:
        time = [0]

    if time_dict_base2reg is None:
        time_dict_base2reg = {0: 0}

    if time_dict_base2switch is None:
        time_dict_base2switch = {0: 0}

    if time_dict_base2cap is None:
        time_dict_base2cap = {0: 0}

    if time_dict_base2QV is None:
        time_dict_base2QV = {0: 0}

    if grid_unit_price_profiles is None:
        grid_unit_price_profiles = 20   # if no grid unit price profiles, assume constant price of 20 $/MWh

    if load_profiles is None:
        load_profiles = 1.0 # if no load profiles, assume scalar load of 1.0
    
    if gen_profiles is None:
        gen_profiles = 1.0 # if no gen profiles, assume scalar gen of 1.0

    if extra_gen_profiles is None:
        extra_gen_profiles = {}



    bess_soc_time = time + [max(time) + 1]

    bus_ids = list(
        set(
            slack
            + [(bus["bus_id"], phase) for bus in load_buses for phase in bus["phases"]]
            + [(bus["bus_id"], phase) for bus in gen_buses for phase in bus["phases"]]
            + [(bus["bus_id"], phase) for bus in cap_buses for phase in bus["phases"]]
            + [(bus["bus_id"], phase) for bus in bess_buses for phase in bus["phases"]]
        )
    )
    bus_v_bounds = {}

    for bus in [slack_bus] + load_buses + gen_buses + cap_buses + bess_buses:
        for phase in bus["phases"]:
            bus_v_bounds[(bus["bus_id"], phase)] = (
                bus.get("v_min", 0.95),
                bus.get("v_max", 1.05),
            )

    # TODO: may need to distinguish line and transformer, but for now, assume they are the same
    lines = lines + transformers + switches

    # convert all devices from list of dicts to dict of dicts using id as key for bus, from_bus, to_bus, line, transformer, regulator
    load_buses = {(bus["bus_id"], phase): bus for bus in load_buses for phase in bus["phases"]}
    gen_buses = {(bus["bus_id"], phase): bus for bus in gen_buses for phase in bus["phases"]}
    cap_buses = {(bus["bus_id"], phase): bus for bus in cap_buses for phase in bus["phases"]}
    bess_buses = {(bus["bus_id"], phase): bus for bus in bess_buses for phase in bus["phases"]}
    lines = {(line["from_bus_id"], line["to_bus_id"], phase): line for line in lines for phase in line["phases"]}
    transformers = {
        (transformer["from_bus_id"], transformer["to_bus_id"], phase): transformer
        for transformer in transformers
        for phase in transformer["phases"]
    }
    regulators = {
        (regulator["from_bus_id"], regulator["to_bus_id"], phase): regulator for regulator in regulators
        for phase in regulator["phases"]
    }
    switches = {
        (switch["from_bus_id"], switch["to_bus_id"], phase): switch for switch in switches
        for phase in switch["phases"]
    }

    # raise error if the graph is not connected
    g = nx.from_edgelist([(edge[0], edge[1]) for edge in lines.keys()])
    if plot_network:
        nx.draw(g, with_labels=True)
    if not nx.is_connected(g):
        raise RuntimeError("The graph is not connected")

    # Sets
    model = pyo.ConcreteModel()
    # Sets
    model.bus = pyo.Set(initialize=bus_ids, dimen=2, doc="Bus.")
    model.slack = pyo.Set(initialize=slack, dimen=2, doc="Slack bus, only 1 in a system.")
    model.gen = pyo.Set(initialize=list(gen_buses.keys()), dimen=2, doc="Generator such as DER.")
    model.cap = pyo.Set(initialize=list(cap_buses.keys()), dimen=2, doc="Capacitor.")
    model.cap_bus_ids = pyo.Set(initialize=[bus_id for bus_id, phase in cap_buses.keys()], dimen=1, doc="Capacitor Bus IDs.")
    # model.phase = pyo.Set(initialize=["a", "b", "c"])
    model.time = pyo.Set(initialize=time, doc="Time for period optimization.")
    model.time_reg = pyo.Set(initialize=list(time_dict_base2reg.values()), doc="Time for period optimization for regulators.")
    model.time_switch = pyo.Set(initialize=list(time_dict_base2switch.values()), doc="Time for period optimization for switches.")
    model.time_cap = pyo.Set(initialize=list(time_dict_base2cap.values()), doc="Time for period optimization for capacitors.")
    model.opt_QV_time = pyo.Set(initialize=list(time_dict_base2QV.values()), doc="Time for period optimization for QV curve.")
    model.bess_soc_time = pyo.Set(initialize=bess_soc_time, doc="Time for battery energy storage system (BESS) soc, will be one more time interval than `time`.")
    model.line = pyo.Set(initialize=list(lines.keys()), dimen=3, doc="Line.")
    model.switch = pyo.Set(initialize=list(switches.keys()), dimen=3, doc="Switch.")
    model.transformer = pyo.Set(initialize=list(transformers.keys()), dimen=3, doc="Transformer.")
    model.regulator = pyo.Set(initialize=list(regulators.keys()), dimen=3, doc="Regulator.")
    model.bess = pyo.Set(initialize=list(bess_buses.keys()), dimen=2, doc="Battery energy storage system (BESS).")

    # Parameters
    model.grid_unit_price = pyo.Param(
        model.time,
        within=pyo.Reals,
        initialize=lambda model, t: grid_unit_price_profiles.get(t, 20) if isinstance(grid_unit_price_profiles, dict) else grid_unit_price_profiles,
        mutable=mutable,
        doc="""
        The grid unit price (LMP) in $/MWh at different time intervals for period optimization.
        """
    )

    
    
    if isinstance(load_profiles, dict):
        model.load_p = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'pl_{p}', 0) - extra_gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'p', 0),
            mutable=mutable,
            doc="""
            The real power load at bus i, phase p, time t in per unit.
            Where i is the bus id, p is the phase, t is the time.
            """
        )
        model.load_q = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'ql_{p}', 0) 
            - extra_gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'q', 0),
            mutable=mutable,
            doc="""
            The reactive power load at bus i, phase p, time t in per unit. 
            """
        )

    else:
        model.load_p = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_buses.get((i, p), {}).get("pl_" + p, 0)
            - extra_gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'p', 0),
            mutable=mutable,
            doc="""
            The real power load at bus i, phase p, time t in per unit.
            """
        )
        model.load_q = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_buses.get((i, p), {}).get("ql_" + p, 0)
            - extra_gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'q', 0),
            mutable=mutable,
            doc="""
            The reactive power load at bus i, phase p, time t in per unit. The capacitor is modeled as negative reactive load and subtracted from the load.
            """
        )

    model.load_q_cap = pyo.Param(
            model.cap,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: cap_buses.get((i, p), {}).get("q" + p, 0),
            mutable=mutable,
            doc="""
            The reactive power of the capacitor at bus i, phase p, time t in per unit.
            """
        )

        #load reactive power is based on the state of the capacitor and the load reactive power, if 

    model.line_rating = pyo.Param(
        model.line,
        within=pyo.Any,
        initialize=lambda model, i, j, p: lines[i, j, p][f"p{p}_max"],
        mutable=mutable,
        doc="""
        The rating of the line from bus i to bus j, phase p in per unit.
        """
    )

    model.line_R = pyo.Param(
        model.line,
        domain=pyo.Any,
        initialize=lambda model, i, j, p: {
            "raa": lines[i, j, p]["raa"],
            "rab": lines[i, j, p]["rab"],
            "rac": lines[i, j, p]["rac"],
            "rbb": lines[i, j, p]["rbb"],
            "rbc": lines[i, j, p]["rbc"],
            "rcc": lines[i, j, p]["rcc"],
        },
        mutable=mutable,
        doc="""
        The resistance of the line from bus i to bus j, phase p in per unit.
        
        - raa: resistance for phase a
        - rab: resistance for phase a-b mutual
        - rac: resistance for phase a-c mutual
        - rbb: resistance for phase b
        - rbc: resistance for phase b-c mutual
        - rcc: resistance for phase c
        """
    )
    model.line_X = pyo.Param(
        model.line,
        domain=pyo.Any,
        initialize=lambda model, i, j, p: {
            "xaa": lines[i, j, p]["xaa"],
            "xab": lines[i, j, p]["xab"],
            "xac": lines[i, j, p]["xac"],
            "xbb": lines[i, j, p]["xbb"],
            "xbc": lines[i, j, p]["xbc"],
            "xcc": lines[i, j, p]["xcc"],
        },
        mutable=mutable,
        doc="""
        The reactance of the line from bus i to bus j, phase p in per unit.

        - xaa: reactance for phase a
        - xab: reactance for phase a-b mutual
        - xac: reactance for phase a-c mutual
        - xbb: reactance for phase b
        - xbc: reactance for phase b-c mutual
        - xcc: reactance for phase c
        """
    )
    model.transformer_R = pyo.Param(
        model.transformer,
        domain=pyo.Any,
        initialize=lambda model, i, j, p: {
            "raa": transformers[i, j, p]["raa"],
            "rab": transformers[i, j, p]["rab"],
            "rac": transformers[i, j, p]["rac"],
            "rbb": transformers[i, j, p]["rbb"],
            "rbc": transformers[i, j, p]["rbc"],
            "rcc": transformers[i, j, p]["rcc"],
        },
        mutable=mutable,
        doc="""
        The resistance of the transformer from bus i to bus j, phase p in per unit.

        - raa: resistance for phase a
        - rab: resistance for phase a-b mutual
        - rac: resistance for phase a-c mutual
        - rbb: resistance for phase b
        - rbc: resistance for phase b-c mutual
        - rcc: resistance for phase c
        """
    )
    model.transformer_X = pyo.Param(
        model.transformer,
        domain=pyo.Any,
        initialize=lambda model, i, j, p: {
            "xaa": transformers[i, j, p]["xaa"],
            "xab": transformers[i, j, p]["xab"],
            "xac": transformers[i, j, p]["xac"],
            "xbb": transformers[i, j, p]["xbb"],
            "xbc": transformers[i, j, p]["xbc"],
            "xcc": transformers[i, j, p]["xcc"],
        },
        mutable=mutable,
        doc="""
        The reactance of the transformer from bus i to bus j, phase p in per unit.

        - xaa: reactance for phase a
        - xab: reactance for phase a-b mutual
        - xac: reactance for phase a-c mutual
        - xbb: reactance for phase b
        - xbc: reactance for phase b-c mutual
        - xcc: reactance for phase c
        """
    )

    if isinstance(gen_profiles, dict) and gen_profiles:
        model.gen_p_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'p{p}_min', 0),
                gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'p{p}_max', 0),
            ),
            mutable=mutable,
            doc="""
            The real power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
        model.gen_q_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_buses.get((i, p), {}).get("s" + p + "_max", 0) * 0.44 * -1,
                gen_buses.get((i, p), {}).get("s" + p + "_max", 0) * 0.44,
            ),
            mutable=mutable,
            doc="""
            The reactive power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
        model.gen_s_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_buses.get((i, p), {}).get("s" + p + "_min", 0),
                gen_buses.get((i, p), {}).get("s" + p + "_max", 0),
            ),
            mutable=mutable,
            doc="""
            The apparent power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
    else:
        model.gen_p_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_buses.get((i, p), {}).get("p" + p + "_min", 0),
                gen_buses.get((i, p), {}).get("p" + p + "_max", 0),
            ),
            mutable=mutable,
            doc="""
            The real power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
        model.gen_q_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_buses.get((i, p), {}).get("s" + p + "_min", 0) * 0.44 * -1,
                gen_buses.get((i, p), {}).get("s" + p + "_max", 0) * 0.44,
            ),
            mutable=mutable,
            doc="""
            The reactive power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )

        model.gen_s_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_buses.get((i, p), {}).get("s" + p + "_min", 0),
                gen_buses.get((i, p), {}).get("s" + p + "_max", 0),
            ),
            mutable=mutable,
            doc="""
            The apparent power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )


    model.bess_soc_init = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get("soc_init", 0.5),
        mutable=mutable,
        doc="""
        The initial state of charge of the battery at bus i, phase p in per unit.
        """
    )

    model.bess_capacity = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get("capacity_" + p, 0),
        mutable=mutable,
        doc="""
        The capacity of the battery at bus i, phase p in (per unit * time interval).
        """
    )

    model.bess_soc_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("soc" + p + "_min", 0.2),
            bess_buses.get((i, p), {}).get("soc" + p + "_max", 1.0),
        ),
        mutable=mutable,
        doc="""
        The state of charge bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_p_charge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("p" + p + "_charge_min", 0),
            bess_buses.get((i, p), {}).get("p" + p + "_charge_max", 0),
        ),
        mutable=mutable,
        doc="""
        The real power charging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_q_charge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("q" + p + "_charge_min", 0),
            bess_buses.get((i, p), {}).get("q" + p + "_charge_max", 0),
        ),
        mutable=mutable,
        doc="""
        The reactive power charging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_p_discharge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("p" + p + "_discharge_min", 0),
            bess_buses.get((i, p), {}).get("p" + p + "_discharge_max", 0),
        ),
        mutable=mutable,
        doc="""
        The real power discharging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_q_discharge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("q" + p + "_discharge_min", 0),
            bess_buses.get((i, p), {}).get("q" + p + "_discharge_max", 0),
        ),
        mutable=mutable,
        doc="""
        The reactive power discharging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_s_charge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("s" + p + "_charge_min", 0),
            bess_buses.get((i, p), {}).get("s" + p + "_charge_max", bess_buses.get((i, p), {}).get("s" + p + "_max")),
        ),
        mutable=mutable,
        doc="""
        The apparent power charging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_s_discharge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("s" + p + "_discharge_min", 0),
            bess_buses.get((i, p), {}).get("s" + p + "_discharge_max", bess_buses.get((i, p), {}).get("s" + p + "_max")),
        ),
        mutable=mutable,
        doc="""
        The apparent power discharging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_s_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("s" + p + "_min", 0),
            bess_buses.get((i, p), {}).get("s" + p + "_max"),
        ),
        mutable=mutable,
        doc="""
        The apparent power bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    model.bess_charge_efficiency = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get(
            "charge_efficiency", 1
        ),
        mutable=mutable,
        doc="""
        The charging efficiency of the battery at bus i, phase p in per unit.
        """
    )

    model.bess_discharge_efficiency = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get(
            "discharge_efficiency", 1
        ),
        mutable=mutable,
        doc="""
        The discharging efficiency of the battery at bus i, phase p in per unit.
        """
    )

    model.bus_v_squared_bounds = pyo.Param(
        model.bus,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bus_v_bounds[i, p][0] ** 2,
            bus_v_bounds[i, p][1] ** 2,
        ),
        mutable=mutable,
        doc="""
        The voltage squared bounds (min, max) for optimization at bus i, phase p in per unit.
        
        In the case of multi-phase distribution system, we use the linear approximation, thus ignore the phase angle of voltage, only consider the magnitude.
        """
    )

    # Variables
    model.slack_p = pyo.Var(
        model.slack,
        model.time,
        within=pyo.Reals,
        doc="""
        The real power generation for dispatch after optimization at bus i, phase p, time t in per unit.
        
        The net real load of the distribution system will be compensated by the slack bus.
        """
    )
    model.slack_q = pyo.Var(
        model.slack,
        model.time,
        within=pyo.Reals,
        doc="""
        The reactive power generation for dispatch after optimization at bus i, phase p, time t in per unit.
        
        The net reactive load of the distribution system will be compensated by the slack bus.
        """
    )
    model.gen_p = pyo.Var(
        model.gen,
        model.time,
        within=pyo.Reals,
        initialize=lambda model, i, p, t: 0.0,
        doc="""
        The real power generation for dispatch after optimization at generator i, phase p, time t in per unit.
        """
    )

    if if_opt_reg_tap:
        model.regulator_tap_bounds = pyo.Param(
        model.regulator,
        within=pyo.Any,
        initialize=lambda model, i, j, p: (
            regulators[i, j, p]["tap_min"],
            regulators[i, j, p]["tap_max"],
        ),
        doc="""
        The tap position bounds of the regulator from bus i to bus j, phase p in per unit.

        - tap_a: tap position for phase a, equals to :math:`v_i / v_j`
        - tap_b: tap position for phase b, equals to :math:`v_i / v_j`
        - tap_c: tap position for phase c, equals to :math:`v_i / v_j`
        """
        )
        model.regulator_tap = pyo.Var(
            model.regulator,
            model.time_reg,
            within=pyo.Integers,
            initialize=lambda model, i, j, p, t: regulators[i, j, p].get(f"tap_{p}", 0),
            
            doc="""
            The tap position of the regulator from bus i to bus j, phase p in per unit.

            - tap_a: tap position for phase a, equals to :math:`v_i / v_j`
            - tap_b: tap position for phase b, equals to :math:`v_i / v_j`
            - tap_c: tap position for phase c, equals to :math:`v_i / v_j`
        """
        )
    else:
        model.regulator_tap = pyo.Param(
            model.regulator,
            within=pyo.Any,
            initialize=lambda model, i, j, p: regulators[i, j, p][f"tap_{p}"],
            mutable=mutable,
            doc="""
            The tap position of the regulator from bus i to bus j, phase p in per unit.
            """
        )



    if if_opt_switch_state:
        model.switch_state = pyo.Var(
            model.switch,
            model.time_switch,
            within=pyo.Binary,
            initialize=lambda model, i, j, p, t: switches[i, j, p].get(f"state_{p}", 1),
            doc="""
            The state of the switch from bus i to bus j, phase p in per unit.
            Binary variable: 0 = open, 1 = closed
            """
        )
    else:
        model.switch_state = pyo.Param(
            model.switch,
            model.time_switch,
            within=pyo.Any,
            initialize=lambda model, i, j, p, t: switches[i, j, p][f"state_{p}"],
            mutable=mutable,
            doc="""
            The state of the switch from bus i to bus j, phase p in per unit.
            Binary variable: 0 = open, 1 = closed
            """
        )
    
    if if_opt_cap_state:
        model.cap_state = pyo.Var(
            model.cap_bus_ids,
            model.time_cap,
            within=pyo.Binary,
            initialize=lambda model, i, t: cap_buses.get((i, 'a'), {}).get("status", 1) if (i, 'a') in cap_buses else 
                                           cap_buses.get((i, 'b'), {}).get("status", 1) if (i, 'b') in cap_buses else 
                                           cap_buses.get((i, 'c'), {}).get("status", 1),
            doc="""
            The state of the capacitor at bus i, time t in per unit.   
            """
        )
        
  
    else:
        model.cap_state = pyo.Param(
            model.cap_bus_ids,
            model.time_cap,
            within=pyo.Binary,
            initialize=lambda model, i, t: cap_buses.get((i, 'a'), {}).get("status", 1) if (i, 'a') in cap_buses else 
                                           cap_buses.get((i, 'b'), {}).get("status", 1) if (i, 'b') in cap_buses else 
                                           cap_buses.get((i, 'c'), {}).get("status", 1),
            doc="""
            The state of the capacitor at bus i, time t in per unit.   
            """
        )

   

    if if_opt_Q:
        model.gen_q = pyo.Var(
            model.gen,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: 0.0,
            doc="""
            The reactive power generation for dispatch after optimization at generator i, phase p, time t in per unit.
            """
        )
    else:
        model.gen_q = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: 0,
            mutable=True,
            doc="""
            The dummy reactive power generation as parameters with zero value after optimization at generator i, phase p, time t in per unit.
            """
        )

    model.bess_charge_decision_p = pyo.Var(
        model.bess,
        model.time,
        within=pyo.Binary,
        doc="""
        The binary variable for reactive charging status of the battery at bess i, phase p, time t.
        """
    )

    model.bess_charge_p = pyo.Var(
        model.bess,
        model.time,
        within=pyo.Reals,
        initialize=lambda model, i, p, t: 0.0,
        doc="""
        The real power charging for dispatch after optimization at bess i, phase p, time t in per unit.
        """
    )

    model.bess_discharge_p = pyo.Var(
        model.bess,
        model.time,
        within=pyo.Reals,
        doc="""
            The real power discharging for dispatch after optimization at bess i, phase p, time t in per unit.
            """
    )

    if if_opt_Q:
        model.bess_charge_decision_q = pyo.Var(
            model.bess,
            model.time,
            within=pyo.Binary,
            doc="""
            The binary variable for real charging status of the battery at bess i, phase p, time t.
            """
        )

        model.bess_charge_q = pyo.Var(
            model.bess,
            model.time,
            within=pyo.Reals,
            doc="""
            The reactive power charging for dispatch after optimization at bess i, phase p, time t in per unit.
            """
        )

        model.bess_discharge_q = pyo.Var(
            model.bess,
            model.time,
            within=pyo.Reals,
            doc="""
            The reactive power discharging for dispatch after optimization at bess i, phase p, time t in per unit.
            """
        )
    else:
        model.bess_charge_decision_q = pyo.Param(
            model.bess,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: 0,
            mutable=True,
            doc="""
            The dummy binary variable as parameters with zero value status of the battery at bess i, phase p, time t.
            """
        )

        model.bess_charge_q = pyo.Param(
            model.bess,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: 0,
            mutable=True,
            doc="""
            The dummy reactive power charging as parameters with zero value after optimization at bess i, phase p, time t in per unit.
            """
        )

        model.bess_discharge_q = pyo.Param(
            model.bess,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: 0,
            mutable=True,
            doc="""
            The dummy reactive power discharging as parameters with zero value after optimization at bess i, phase p, time t in per unit.
            """
        )

    model.bess_soc = pyo.Var(
        model.bess,
        model.bess_soc_time,
        within=pyo.Reals,
        doc="""
        The state of charge of the battery at bess i, phase p, time t in per unit.
        """
    )

    model.v_squared = pyo.Var(
        model.bus,
        model.time,
        within=pyo.NonNegativeReals,
        initialize=1.0,
        doc="""
        The voltage squared for optimization at bus i, phase p, time t in per unit.
        """
    )
    model.p_line_flow = pyo.Var(
        model.line, model.time, within=pyo.Reals, initialize=0,
        doc="""
        The real power flow at line from bus i to bus j, phase p, time t in per unit.
        """
    )
    model.q_line_flow = pyo.Var(
        model.line, model.time, within=pyo.Reals, initialize=0,
        doc="""
        The reactive power flow at line from bus i to bus j, phase p, time t in per unit.
        """
    )

    def gen_p_bounds_rule(model, i, p, t):
        return (pyo.value(model.gen_p_bounds[i, p, t])[0], model.gen_p[i, p, t], pyo.value(model.gen_p_bounds[i, p, t])[1])
    model.cons_gen_p_bounds = pyo.Constraint(model.gen, model.time, rule=gen_p_bounds_rule,
                                             doc="""
                                             The real power generation bounds for optimization at generator i, phase p, time t in per unit.
                                             """)
    
    approx_side_k_PV = 8  # number of linear segments over half circle
    model.approx_side_PV = pyo.RangeSet(1, approx_side_k_PV)
    def gen_linear_limit_rule(model, i, p, t, l):
        gamma = math.pi / approx_side_k_PV
        angle = l * gamma
        cos_val = math.cos(angle)
        sin_val = math.sin(angle)
        s_max = pyo.value(model.gen_s_bounds[i, p, t])[1]
        return (-s_max,
                cos_val * model.gen_p[i, p, t] + sin_val * model.gen_q[i, p, t],
                s_max)
    
    model.cons_gen_linear_limit = pyo.Constraint(model.gen, model.time, model.approx_side_PV, rule= gen_linear_limit_rule,
                                                  doc="""
                                                  The real power generation bounds for optimization at generator i, phase p, time t in per unit.
                                                  """)

    
    
    # def gen_q_bounds_rule(model, i, p, t):
    #     return (pyo.value(model.gen_q_bounds[i, p, t])[0], model.gen_q[i, p, t], pyo.value(model.gen_q_bounds[i, p, t])[1])
    # model.cons_gen_q_bounds = pyo.Constraint(model.gen, model.time, rule=gen_q_bounds_rule,
    #                                              doc="""
    #                                              The reactive power generation bounds for optimization at generator i, phase p, time t in per unit.
    #                                              """)
    

    
    # if if_opt_Q:
        # pw_pts = {(i, p, t): [s * pyo.value(model.gen_s_bounds[i, p, t])[1] for s in [0.0, 0.05, 0.051, 0.2, 0.898, 1]]  for (i, p) in model.gen for t in model.time}
        # gen_p_q_range_lower_bound = {(i, p, t): [s * pyo.value(model.gen_s_bounds[i, p, t])[1] for s in [0.0, 0.0, -0.11, -0.44, -0.44, 0]] for (i, p) in model.gen for t in model.time}
        # gen_p_q_range_upper_bound = {(i, p, t): [s * pyo.value(model.gen_s_bounds[i, p, t])[1] for s in [0.0, 0.0, 0.11, 0.44, 0.44, 0]] for (i, p) in model.gen for t in model.time} 
       
        
 
        # model.con_p_q_lower_bound = Piecewise(model.gen, model.time, model.gen_q, model.gen_p,
        #                           pw_constr_type='UB',# y<=f(x)
        #                           pw_pts=pw_pts,
        #                           f_rule=gen_p_q_range_upper_bound,
        #                           unbounded_domain_var=True,
        #                           pw_repn='INC')#           

        # model.con_p_q_upper_bound = Piecewise(model.gen, model.time, model.gen_q, model.gen_p,
        #                           pw_constr_type='LB',# y>=f(x)
        #                           pw_pts=pw_pts,
        #                           unbounded_domain_var=True,
        #                           f_rule=gen_p_q_range_lower_bound,
        #                           pw_repn='INC') #MC 
        

    if if_opt_QV_curve:
        
        model.gen_qv_V1 = pyo.Var(model.gen, model.opt_QV_time, within=pyo.Reals, bounds=(0.82, 0.98), initialize=0.95, 
                            doc="""
                            The V1 point in QV curve.
                            """)#bounds=(0.82, 0.98)
        
        model.gen_qv_V2 = pyo.Var(model.gen, model.opt_QV_time, within=pyo.Reals, bounds=(0.97, 1), initialize=0.985, 
                            doc="""
                            The V2 point in QV curve.
                            """)#bounds=(0.97, 1)
        
        model.gen_qv_V3 = pyo.Var(model.gen, model.opt_QV_time, within=pyo.Reals, bounds=(1, 1.03), initialize=1.0, 
                            doc="""
                            The V3 point in QV curve.
                            """)#bounds=(1, 1.03)
        
        model.gen_qv_V4 = pyo.Var(model.gen, model.opt_QV_time, within=pyo.Reals, bounds=(1.02, 1.18), initialize=1.025, 
                            doc="""
                            The V4 point in QV curve.
                            """)#bounds=(1.02, 1.18)
        
    # category B, binary and big M method
        def  gen_qv_v1_v2_rule(model, i, p, t):
            return model.gen_qv_V1[i, p, t] <= model.gen_qv_V2[i, p, t] - 0.02
        model.gen_qv_v1_v2 = pyo.Constraint(model.gen, model.opt_QV_time, rule=gen_qv_v1_v2_rule,
                                           doc="""
                                           The V1 point is less than the V2 point.
                                           """)
        
        def  gen_qv_v3_v4_rule(model, i, p, t):
            return model.gen_qv_V4[i, p, t] >= model.gen_qv_V3[i, p, t] + 0.02
        model.gen_qv_v3_v4 = pyo.Constraint(model.gen, model.opt_QV_time, rule=gen_qv_v3_v4_rule,
                                           doc="""
                                           The V3 point is less than the V4 point.
                                           """)
        
        def  gen_qv_v2_v3_rule(model, i, p, t):
            return model.gen_qv_V2[i, p, t] <= model.gen_qv_V3[i, p, t] - 0.01
        model.gen_qv_v2_v3 = pyo.Constraint(model.gen, model.opt_QV_time, rule=gen_qv_v2_v3_rule,
                                           doc="""
                                           The V2 point is less than the V3 point.
                                           """)

        def same_droop_rule(model, i, p, t):
            return (model.gen_qv_V2[i, p, t] - model.gen_qv_V1[i, p, t]) == model.gen_qv_V4[i, p, t] - model.gen_qv_V3[i, p, t]
        model.same_droop = pyo.Constraint(model.gen, model.opt_QV_time, rule=same_droop_rule,
                                           doc="""
                                           The V1 point is equal to the V2 point.
                                           """)
        
        # model.gen_qv_range1 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 1,
        #                              doc="""
        #                              voltage is less than V1. 
        #                              """)
        # model.gen_qv_range2 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 0,
        #                              doc="""
        #                              voltage is between V1 and V2.
        #                              """)
        # model.gen_qv_range3 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 0,
        #                              doc="""
        #                              voltage is between V2 and V3.
        #                              """)
        # model.gen_qv_range4 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 0,
        #                              doc="""
        #                              voltage is between V3 and V4.
        #                              """)
        # model.gen_qv_range5 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 0,
        #                              doc="""
        #                              voltage is greater than V4.
        #                              """)
        


        
        
        # def range_logic_rule(model, i, p, t):
        #         return model.gen_qv_range1[i, p, t] + model.gen_qv_range2[i, p, t] + model.gen_qv_range3[i, p, t] + model.gen_qv_range4[i, p, t] + model.gen_qv_range5[i, p, t] == 1
        # model.range_logic = pyo.Constraint(model.gen, model.time, rule=range_logic_rule,
        #                                    doc="""
        #                                    The voltage is in one of the five ranges.
        #                                    """)
        
  
        
        # # V less than V1
        # M1 = 2
        # def v_less_than_v1_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return model.gen_qv_V1[i, p, time_dict_base2QV[t]] - ((model.v_squared[i, p, t] + 1) / 2) <= model.gen_qv_range1[i, p, t] * M1
        #     else:
        #         return pyo.Constraint.Skip
            
        # model.v_less_than_v1 = pyo.Constraint(model.gen, model.time, rule=v_less_than_v1_rule,
        #                                    doc="""
        #                                    The voltage is less than the V1 point.
        #                                    """)
        
        
        # # V between V1 and V2
        # def v_between_v1_and_v2_lower_bound_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V1[i, p, time_dict_base2QV[t]] * model.gen_qv_range2[i, p, t] 
        #     else:
        #         return pyo.Constraint.Skip
        # model.v_between_v1_and_v2_lower_bound = pyo.Constraint(model.gen, model.time, rule=v_between_v1_and_v2_lower_bound_rule,
        #                                    doc="""
        #                                    The voltage is between the V1 and V2 points.
        #                                    """)
        
        # def v_between_v1_and_v2_upper_bound_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V2[i, p, time_dict_base2QV[t]] * model.gen_qv_range2[i, p, t] + (1 - model.gen_qv_range2[i, p, t]) * M1
        #     else:
        #         return pyo.Constraint.Skip
        # model.v_between_v1_and_v2_upper_bound = pyo.Constraint(model.gen, model.time, rule=v_between_v1_and_v2_upper_bound_rule,
        #                                    doc="""
        #                                    The voltage is between the V1 and V2 points.
        #                                    """)
        
        # # # V between V2 and V3
        # def v_between_v2_and_v3_lower_bound_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V2[i, p, time_dict_base2QV[t]] * model.gen_qv_range3[i, p, t] 
        #     else:
        #         return pyo.Constraint.Skip
        # model.v_between_v2_and_v3_lower_bound = pyo.Constraint(model.gen, model.time, rule=v_between_v2_and_v3_lower_bound_rule,
        #                                    doc="""
        #                                    The voltage is between the V2 and V3 points.
        #                                    """)
        
        # def v_between_v2_and_v3_upper_bound_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V3[i, p, time_dict_base2QV[t]] * model.gen_qv_range3[i, p, t] + (1 - model.gen_qv_range3[i, p, t]) * M1
        #     else:
        #         return pyo.Constraint.Skip
        # model.v_between_v2_and_v3_upper_bound = pyo.Constraint(model.gen, model.time, rule=v_between_v2_and_v3_upper_bound_rule,
        #                                    doc="""
        #                                    The voltage is between the V2 and V3 points.
        #                                    """)
        
        # # # V between V3 and V4
        # def v_between_v3_and_v4_lower_bound_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V3[i, p, time_dict_base2QV[t]] * model.gen_qv_range4[i, p, t] 
        #     else:
        #         return pyo.Constraint.Skip  
        # model.v_between_v3_and_v4_lower_bound = pyo.Constraint(model.gen, model.time, rule=v_between_v3_and_v4_lower_bound_rule,
        #                                    doc="""
        #                                    The voltage is between the V3 and V4 points.
        #                                    """) 
        
        # def v_between_v3_and_v4_upper_bound_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V4[i, p, time_dict_base2QV[t]] * model.gen_qv_range4[i, p, t] + (1 - model.gen_qv_range4[i, p, t]) * M1
        #     else:
        #         return pyo.Constraint.Skip
        # model.v_between_v3_and_v4_upper_bound = pyo.Constraint(model.gen, model.time, rule=v_between_v3_and_v4_upper_bound_rule,
        #                                    doc="""
        #                                    The voltage is between the V3 and V4 points.
        #                                    """)
        
        # # V greater than V4
        # def v_greater_than_v4_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         return (model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V4[i, p, time_dict_base2QV[t]] * model.gen_qv_range5[i, p, t] 
        #     else:
        #         return pyo.Constraint.Skip  
        # model.v_greater_than_v4 = pyo.Constraint(model.gen, model.time, rule=v_greater_than_v4_rule,
        #                                    doc="""
        #                                    The voltage is greater than the V4 point.
        #                                    """)

        # def q_v_curve_rule(model, i, p, t):
        #     if (i, p) in model.gen:
        #         S = pyo.value(model.gen_s_bounds[i, p, t])[1]
        #         return model.gen_q[i, p, t] ==  0.44 * S * model.gen_qv_range1[i, p, t] 
        #     + model.gen_qv_range2[i, p, t] * ((model.gen_qv_V2[i, p, time_dict_base2QV[t]] - (model.v_squared[i, p, t] + 1) / 2) / 
        #                       (model.gen_qv_V2[i, p, time_dict_base2QV[t]] - model.gen_qv_V1[i, p, time_dict_base2QV[t]])) * 0.44 * S 
        #     + 0 * model.gen_qv_range3[i, p, t]
        #     + model.gen_qv_range4[i, p, t] * ((model.gen_qv_V3[i, p, time_dict_base2QV[t]] - (model.v_squared[i, p, t] + 1) / 2) / 
        #                       (model.gen_qv_V4[i, p, time_dict_base2QV[t]] - model.gen_qv_V3[i, p, time_dict_base2QV[t]])) * 0.44 * S 
        #     + model.gen_qv_range5[i, p, t] * -0.44 * S 
        # model.q_v_curve = pyo.Constraint(model.gen, model.time, rule=q_v_curve_rule,
        #                                    doc="""
        #                                    The reactive power is between 0 and -0.44S.
        #                                    """) 
        
        



#category A, disjunction method

        # def qv_range1_rule(disj, i, p, t):
        #     if (i, p) in model.gen:
        #         disj.v = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V1[i, p, time_dict_base2QV[t]])
        #         disj.q = Constraint(expr=model.gen_q[i, p, t] == 0.25 * pyo.value(model.gen_s_bounds[i, p, t])[1])
        #     else:
        #         return pyo.Constraint.Skip
            
        # def qv_range2_rule(disj, i, p, t):
        #     if (i, p) in model.gen:
        #         disj.v_low = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V1[i, p, time_dict_base2QV[t]])
        #         disj.v_high = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V4[i, p, time_dict_base2QV[t]])
        #         S = pyo.value(model.gen_s_bounds[i, p, t])[1]
        #         slope_expr = (0.5 * S * (model.v_squared[i, p, t] + 1) - 0.25 * S * (model.gen_qv_V1[i, p, time_dict_base2QV[t]] + model.gen_qv_V4[i, p, time_dict_base2QV[t]])) /(model.gen_qv_V1[i, p, time_dict_base2QV[t]] - model.gen_qv_V4[i, p, time_dict_base2QV[t]])
        #         disj.q = Constraint(expr=model.gen_q[i, p, t] == slope_expr)
        #     else:
        #         return pyo.Constraint.Skip
            
        # def qv_range3_rule(disj, i, p, t):
        #     if (i, p) in model.gen:
        #         disj.v = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V4[i, p, time_dict_base2QV[t]])
        #         disj.q = Constraint(expr=model.gen_q[i, p, t] == -0.25 * pyo.value(model.gen_s_bounds[i, p, t])[1])
        #     else:
        #         return pyo.Constraint.Skip
            
        # model.gen_qv_range1 = Disjunct(model.gen, model.time, rule=qv_range1_rule)
        # model.gen_qv_range2 = Disjunct(model.gen, model.time, rule=qv_range2_rule)
        # model.gen_qv_range3 = Disjunct(model.gen, model.time, rule=qv_range3_rule)


        # def qv_disjunction_rule(model, i, p, t):
        #     return [model.gen_qv_range1[i, p, t],
        #             model.gen_qv_range2[i, p, t],
        #             model.gen_qv_range3[i, p, t]]

        # model.gen_qv_disjunction = Disjunction(model.gen, model.time, rule=qv_disjunction_rule)
            
        



# category B, disjunction method
        def qv_range1_rule(disj, i, p, t):
            disj.v = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V1[i, p, time_dict_base2QV[t]])
            disj.q = Constraint(expr=(model.gen_q[i, p, t] == 0.44 * pyo.value(model.gen_s_bounds[i, p, t])[1]))

            
        
        def qv_range2_rule(disj, i, p, t):
            disj.v_low = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V1[i, p, time_dict_base2QV[t]])
            disj.v_high = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V2[i, p, time_dict_base2QV[t]])
            S = pyo.value(model.gen_s_bounds[i, p, t])[1]
            slope_expr = ((model.gen_qv_V2[i, p, time_dict_base2QV[t]] - (model.v_squared[i, p, t] + 1) / 2) / 
                              (model.gen_qv_V2[i, p, time_dict_base2QV[t]] - model.gen_qv_V1[i, p, time_dict_base2QV[t]])) * 0.44 * S
            disj.q = Constraint(expr=model.gen_q[i, p, t] == slope_expr)

         
        
        def qv_range3_rule(disj, i, p, t):
            disj.v_low = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V2[i, p, time_dict_base2QV[t]])
            disj.v_high = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V3[i, p, time_dict_base2QV[t]])
            disj.q_zero = Constraint(expr=(model.gen_q[i, p, t] == 0))

          
        
        def qv_range4_rule(disj, i, p, t):
            disj.v_low = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V3[i, p, time_dict_base2QV[t]])
            disj.v_high = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 <= model.gen_qv_V4[i, p, time_dict_base2QV[t]])
            S = pyo.value(model.gen_s_bounds[i, p, t])[1]
            slope_expr = ((model.gen_qv_V3[i, p, time_dict_base2QV[t]] - (model.v_squared[i, p, t] + 1) / 2) / (model.gen_qv_V4[i, p, time_dict_base2QV[t]] - model.gen_qv_V3[i, p, time_dict_base2QV[t]])) * 0.44 * S 
            disj.q = Constraint(expr=model.gen_q[i, p, t] == slope_expr)

        
        
        def qv_range5_rule(disj, i, p, t):
            disj.v_low = Constraint(expr=(model.v_squared[i, p, t] + 1) / 2 >= model.gen_qv_V4[i, p, time_dict_base2QV[t]])
            S = pyo.value(model.gen_s_bounds[i, p, t])[1]
            disj.q = Constraint(expr=model.gen_q[i, p, t] == -0.44 * S)       
        
        
        model.gen_qv_range1 = Disjunct(model.gen, model.time, rule=qv_range1_rule)
        model.gen_qv_range2 = Disjunct(model.gen, model.time, rule=qv_range2_rule)
        model.gen_qv_range3 = Disjunct(model.gen, model.time, rule=qv_range3_rule)
        model.gen_qv_range4 = Disjunct(model.gen, model.time, rule=qv_range4_rule)
        model.gen_qv_range5 = Disjunct(model.gen, model.time, rule=qv_range5_rule)

        def qv_disjunction_rule(model, i, p, t):
            return [model.gen_qv_range1[i, p, t],
                    model.gen_qv_range2[i, p, t],
                    model.gen_qv_range3[i, p, t],
                    model.gen_qv_range4[i, p, t],
                    model.gen_qv_range5[i, p, t]]

        model.gen_qv_disjunction = Disjunction(model.gen, model.time, rule=qv_disjunction_rule)
        
        
      



 


    # if if_opt_Q:
        
    #     model.gen_p_range1 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 1,
    #                                  doc="""
    #                                  The real power is less than 0.05 of the rated power. 
    #                                  """)
    #     model.gen_p_range2 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 0,
    #                                  doc="""
    #                                  The real power is between 0.05 and 0.2 of the rated power.
    #                                  """)
    #     model.gen_p_range3 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 0,
    #                                  doc="""
    #                                  The real power is greater than 0.2 of the rated power.
    #                                  """)
        
    #     def range_logic_rule(model, i, p, t):
    #             return model.gen_p_range1[i, p, t] + model.gen_p_range2[i, p, t] + model.gen_p_range3[i, p, t] == 1
    #     model.range_logic = pyo.Constraint(model.gen, model.time, rule=range_logic_rule,
    #                                        doc="""
    #                                        The real power is in one of the three ranges .
    #                                        """)
    #     M1 = 1.00
    #     # P less than 0.05
    #     def q_zero_lower_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] <= M1 * (1 - model.gen_p_range1[i, p, t]) 
    #     model.q_zero_lower_bound = pyo.Constraint(model.gen, model.time, rule=q_zero_lower_bound_rule,
    #                                   doc="""
    #                                   The reactive power is 0 when the real power is less than 0.05 of the rated power.
    #                                   """)
        
    #     def q_zero_upper_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] >= -M1 * (1 - model.gen_p_range1[i, p, t]) 
    #     model.q_zero_upper_bound = pyo.Constraint(model.gen, model.time, rule=q_zero_upper_bound_rule,
    #                                   doc="""
    #                                   The reactive power is 0 when the real power is less than 0.05 of the rated power.
    #                                   """)  
              
    #     def p_less_than_0_05_rule(model, i, p, t):
    #         return model.gen_p[i, p, t] <= 0.05 * pyo.value(model.gen_s_bounds[i, p, t])[1] * model.gen_p_range1[i, p, t] + (1-model.gen_p_range1[i, p, t]) * M1
    #     model.p_less_than_0_05 = pyo.Constraint(model.gen, model.time, rule=p_less_than_0_05_rule,
    #                                              doc="""
    #                                              The active power is less than 0.05 of the rated power when model.gen_p_range1 is 1.
    #                                              """) 
        
    #     # P between 0.05 and 0.2
    #     def p_between_0_05_and_0_2_lower_bound_rule(model, i, p, t):
    #         return model.gen_p[i, p, t] >= 0.05 * pyo.value(model.gen_s_bounds[i, p, t])[1] * model.gen_p_range2[i, p, t] - (1-model.gen_p_range2[i, p, t]) * M1
    #     model.p_between_0_05_and_0_2_lower_bound = pyo.Constraint(model.gen, model.time, rule=p_between_0_05_and_0_2_lower_bound_rule,
    #                                                    doc="""
    #                                                    The active power is between 0.05 and 0.2 of the rated power when model.gen_p_range2 is 1.
    #                                                    """)
        
    #     def p_between_0_05_and_0_2_upper_bound_rule(model, i, p, t):
    #         return model.gen_p[i, p, t] <= 0.2 * pyo.value(model.gen_s_bounds[i, p, t])[1] * model.gen_p_range2[i, p, t] + (1-model.gen_p_range2[i, p, t]) * M1
    #     model.p_between_0_05_and_0_2_upper_bound = pyo.Constraint(model.gen, model.time, rule=p_between_0_05_and_0_2_upper_bound_rule,
    #                                                    doc="""
    #                                                    The active power is between 0.05 and 0.2 of the rated power when model.gen_p_range2 is 1.
    #                                                    """)
        
    #     def q_linear_lower_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] >= (-0.44 * model.gen_p[i, p, t] / 0.2) * model.gen_p_range2[i, p, t] - M1 * (1 - model.gen_p_range2[i, p, t])
    #     model.q_linear_lower_bound = pyo.Constraint(model.gen, model.time, rule=q_linear_lower_bound_rule,
    #                                        doc="""
    #                                        The reactive power is linear lower bound when model.gen_p_range2 is 1.
    #                                        """)
    #     def q_linear_upper_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] <= (0.44 * model.gen_p[i, p, t] / 0.2 ) * model.gen_p_range2[i, p, t] + M1 * (1 - model.gen_p_range2[i, p, t])
    #     model.q_linear_upper_bound = pyo.Constraint(model.gen, model.time, rule=q_linear_upper_bound_rule,
    #                                        doc="""
    #                                        The reactive power is linear upper bound when model.gen_p_range3 is 1.
    #                                        """) 
        
    #     # P greater than 0.2
    #     def p_greater_than_0_2_rule(model, i, p, t):
    #         return model.gen_p[i, p, t] >= 0.2 * pyo.value(model.gen_s_bounds[i, p, t])[1] * model.gen_p_range3[i, p, t] - (1-model.gen_p_range3[i, p, t]) * M1
    #     model.p_greater_than_0_2 = pyo.Constraint(model.gen, model.time, rule=p_greater_than_0_2_rule,
    #                                                  doc="""
    #                                                  The active power is greater than 0.2 of the rated power when model.gen_p_range3 is 1.
    #                                                  """)
        


    # if if_opt_Q:
        
    #     model.gen_p_range1 = pyo.Var(model.gen, model.time, within=pyo.Binary, initialize=lambda model, i, p, t: 1,
    #                                  doc="""
    #                                  The real power is less than 0.05 of the rated power. 
    #                                  """)

    #     M1 = 1.00
    #     # P less than 0.05
    #     def q_zero_lower_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] <= M1 * (1 - model.gen_p_range1[i, p, t]) 
    #     model.q_zero_lower_bound = pyo.Constraint(model.gen, model.time, rule=q_zero_lower_bound_rule,
    #                                   doc="""
    #                                   The reactive power is 0 when the real power is less than 0.05 of the rated power.
    #                                   """)
        
    #     def q_zero_upper_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] >= -M1 * (1 - model.gen_p_range1[i, p, t]) 
    #     model.q_zero_upper_bound = pyo.Constraint(model.gen, model.time, rule=q_zero_upper_bound_rule,
    #                                   doc="""
    #                                   The reactive power is 0 when the real power is less than 0.05 of the rated power.
    #                                   """)  
              
    #     def p_less_than_0_05_rule(model, i, p, t):
    #         return model.gen_p[i, p, t] <= 0.05 * pyo.value(model.gen_s_bounds[i, p, t])[1] * model.gen_p_range1[i, p, t] + (1-model.gen_p_range1[i, p, t]) * pyo.value(model.gen_s_bounds[i, p, t])[1] * M1
    #     model.p_less_than_0_05 = pyo.Constraint(model.gen, model.time, rule=p_less_than_0_05_rule,
    #                                              doc="""
    #                                              The active power is less than 0.05 of the rated power when model.gen_p_range1 is 1.
    #                                              """) 
        
    #     def p_between_0_05_and_0_2_lower_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] >= -0.22 * model.gen_p[i, p, t] 
    #     model.p_between_0_05_and_0_2_lower_bound = pyo.Constraint(model.gen, model.time, rule=p_between_0_05_and_0_2_lower_bound_rule,
    #                                                              doc="""
    #                                                              The active power is between 0.05 and 0.2 of the rated power when model.gen_p_range2 is 1.
    #                                                              """)
        
    #     def p_between_0_05_and_0_2_upper_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] <= 0.22 * model.gen_p[i, p, t] 
    #     model.p_between_0_05_and_0_2_upper_bound = pyo.Constraint(model.gen, model.time, rule=p_between_0_05_and_0_2_upper_bound_rule,
    #                                                              doc="""
    #                                                              The active power is between 0.05 and 0.2 of the rated power when model.gen_p_range2 is 1.
    #                                                              """)
        
    #     def p_between_0_2_and_0_898_lower_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] >= 4.3137 * model.gen_p[i, p, t] - 4.3137 * pyo.value(model.gen_s_bounds[i, p, t])[1]
    #     model.p_between_0_2_and_0_898_lower_bound = pyo.Constraint(model.gen, model.time, rule=p_between_0_2_and_0_898_lower_bound_rule,
    #                                                              doc="""
    #                                                              The active power is between 0.05 and 0.2 of the rated power when model.gen_p_range2 is 1.
    #                                                              """)
        
    #     def p_between_0_2_and_0_898_upper_bound_rule(model, i, p, t):
    #         return model.gen_q[i, p, t] <= -4.3137 * model.gen_p[i, p, t] + 4.3137 * pyo.value(model.gen_s_bounds[i, p, t])[1]
    #     model.p_between_0_2_and_0_898_upper_bound = pyo.Constraint(model.gen, model.time, rule=p_between_0_2_and_0_898_upper_bound_rule,
    #                                                              doc="""
    #                                                              The active power is between 0.05 and 0.2 of the rated power when model.gen_p_range2 is 1.
    #                                                              """)

        
  
        
        
        



    def bess_p_charge_bounds_rule(model, i, p, t):
        return (pyo.value(model.bess_p_charge_bounds[i, p])[0], model.bess_charge_p[i, p, t], pyo.value(model.bess_p_charge_bounds[i, p])[1])
    model.cons_bess_p_charge_bounds = pyo.Constraint(model.bess, model.time, rule=bess_p_charge_bounds_rule,
                                                     doc="""
                                                     The real power charging bounds for optimization at bess i, phase p, time t in per unit.
                                                     """)
    
    def bess_p_discharge_bounds_rule(model, i, p, t):
        return (pyo.value(model.bess_p_discharge_bounds[i, p])[0], model.bess_discharge_p[i, p, t], pyo.value(model.bess_p_discharge_bounds[i, p])[1])
    model.cons_bess_p_discharge_bounds = pyo.Constraint(model.bess, model.time, rule=bess_p_discharge_bounds_rule,
                                                       doc="""
                                                       The real power discharging bounds for optimization at bess i, phase p, time t in per unit.
                                                       """)
    if if_opt_Q:
        def bess_q_charge_bounds_rule(model, i, p, t):
            return (pyo.value(model.bess_q_charge_bounds[i, p])[0], model.bess_charge_q[i, p, t],
                    pyo.value(model.bess_q_charge_bounds[i, p])[1])

        model.cons_bess_q_charge_bounds = pyo.Constraint(model.bess, model.time, rule=bess_q_charge_bounds_rule,
                                                         doc="""
                                                         The reactive power charging bounds for optimization at bess i, phase p, time t in per unit.
                                                         """)

        def bess_q_discharge_bounds_rule(model, i, p, t):
            return (pyo.value(model.bess_q_discharge_bounds[i, p])[0], model.bess_discharge_q[i, p, t],
                    pyo.value(model.bess_q_discharge_bounds[i, p])[1])

        model.cons_bess_q_discharge_bounds = pyo.Constraint(model.bess, model.time, rule=bess_q_discharge_bounds_rule,
                                                            doc="""
                                                           The reactive power discharging bounds for optimization at bess i, phase p, time t in per unit.
                                                           """)

    def bess_soc_bounds_rule(model, i, p, t):
        return (pyo.value(model.bess_soc_bounds[i, p])[0], model.bess_soc[i, p, t], pyo.value(model.bess_soc_bounds[i, p])[1])
    model.cons_bess_soc_bounds = pyo.Constraint(model.bess, model.time, rule=bess_soc_bounds_rule,
                                                 doc="""
                                                 The state of charge bounds for optimization at bess i, phase p, time t in per unit.
                                                 """)
    
    def bus_v_squared_bounds_rule(model, i, p, t):
        return (pyo.value(model.bus_v_squared_bounds[i, p])[0], model.v_squared[i, p, t], pyo.value(model.bus_v_squared_bounds[i, p])[1])
    model.cons_bus_v_squared_bounds = pyo.Constraint(model.bus, model.time, rule=bus_v_squared_bounds_rule,
                                                      doc="""
                                                      The voltage squared bounds for optimization at bus i, phase p, time t in per unit.
                                                      """)

    # Power balance constraints
    def active_power_balance_rule(model, i, p, t):
        flag = False
        gen_p = 0
        if (i, p) in model.slack:
            gen_p += model.slack_p[i, p, t]
        if (i, p) in model.gen:
            gen_p += model.gen_p[i, p, t]
        if (i, p) in model.bess:
            gen_p += model.bess_discharge_p[i, p, t] - model.bess_charge_p[i, p, t]
        incoming = 0
        outgoing = 0
        for k, l, _p in model.line:
            if _p == p:
                if l == i:
                    incoming += model.p_line_flow[k, l, p, t]
                    flag = True
                if k == i:
                    outgoing += model.p_line_flow[k, l, p, t]
                    flag = True
        
        # ValueError: Invalid constraint expression.
        # The constraint expression resolved to a trivial Boolean (True) instead of a Pyomo object.
        # Please modify your rule to return Constraint.Feasible instead of True.
        # Reason: during some situations, such as open some switches, some buses will be isolated, in this case,
        # the active power balance rule below will become constant, e.g. 0 == 0, which is supported by Pyomo
        # we will use pyo.Constraint.Skip to replace the constant True
        if not flag:
            return pyo.Constraint.Skip
        return gen_p - model.load_p[i, p, t] == outgoing - incoming

    model.cons_active_power_balance = pyo.Constraint(
        model.bus, model.time, rule=active_power_balance_rule,
        doc="""
        The active power balance constraint at bus i, phase p, time t in per unit.
        
        All the real power generations (including the slack bus, generators, and batteries), and loads should be balanced at each bus.
        """
    )

    def reactive_power_balance_rule(model, i, p, t):
        flag = False
        gen_q = 0
        if (i, p) in model.slack:
            gen_q += model.slack_q[i, p, t]
        if (i, p) in model.gen:
            gen_q += model.gen_q[i, p, t]
        if (i, p) in model.cap:
            gen_q += model.load_q_cap[i, p, t] * model.cap_state[i, time_dict_base2cap[t]]
        incoming = 0
        outgoing = 0
        for k, l, _p in model.line:
            if _p == p:
                if l == i:
                    incoming += model.q_line_flow[k, l, p, t]
                    flag = True
                if k == i:
                    outgoing += model.q_line_flow[k, l, p, t]
                    flag = True
        if not flag:
            return pyo.Constraint.Skip
        return gen_q - model.load_q[i, p, t] == outgoing - incoming

    model.cons_reactive_power_balance = pyo.Constraint(
        model.bus, model.time, rule=reactive_power_balance_rule,
        doc="""
        The reactive power balance constraint at bus i, phase p, time t in per unit.
        
        All the reactive power generations (including the slack bus, and generators), and loads should be balanced at each bus.
        """
    )
    M = 3
    epsilon = 0
    def line_with_switch_p_flow_lower_bound_rule(model, i, j, p, t):
        if (i, j, p) in model.switch:
            # When switch is open (status=0), force power flows to 0
            # When switch is closed (status=1), enforce line rating constraint or skip
            return model.p_line_flow[i, j, p, t] + model.switch_state[i, j, p, time_dict_base2switch[t]] * M >= -epsilon
        else:
            return pyo.Constraint.Skip
    model.cons_line_p_lower_bound = pyo.Constraint(
        model.line, model.time, rule=line_with_switch_p_flow_lower_bound_rule,
        doc="""
        Additional line flow constraint considering the switch state. If the switch is open, the power flow is forced to 0; otherwise, it is just the original line flow.
        """
    )
    def line_with_switch_p_flow_upper_bound_rule(model, i, j, p, t):
        if (i, j, p) in model.switch:
            return model.p_line_flow[i, j, p, t] - model.switch_state[i, j, p, time_dict_base2switch[t]] * M <= epsilon
        else:
            return pyo.Constraint.Skip
    model.cons_line_p_upper_bound = pyo.Constraint(
        model.line, model.time, rule=line_with_switch_p_flow_upper_bound_rule,
        doc="""
        Additional line flow constraint considering the switch state. If the switch is open, the power flow is forced to 0; otherwise, it is just the original line flow.
        """
    )
    def line_with_switch_q_flow_lower_bound_rule(model, i, j, p, t):
        if (i, j, p) in model.switch:
            return model.q_line_flow[i, j, p, t] + model.switch_state[i, j, p, time_dict_base2switch[t]] * M >= -epsilon
        else:
            return pyo.Constraint.Skip
    model.cons_line_q_lower_bound = pyo.Constraint(
        model.line, model.time, rule=line_with_switch_q_flow_lower_bound_rule,
        doc="""
        Additional line flow constraint considering the switch state. If the switch is open, the power flow is forced to 0; otherwise, it is just the original line flow.
        """
    )
    def line_with_switch_q_flow_upper_bound_rule(model, i, j, p, t):
        if (i, j, p) in model.switch:
            return model.q_line_flow[i, j, p, t] - model.switch_state[i, j, p, time_dict_base2switch[t]] * M <= epsilon
        else:
            return pyo.Constraint.Skip
    model.cons_line_q_upper_bound = pyo.Constraint(
        model.line, model.time, rule=line_with_switch_q_flow_upper_bound_rule,
        doc="""
        Additional line flow constraint considering the switch state. If the switch is open, the power flow is forced to 0; otherwise, it is just the original line flow.
        """
    )

    # Voltage drop constraint (LinDistFlow form), 3-phase LinDistFlow (https://nlaws.github.io/LinDistFlow/dev/math/)
    def voltage_drop_cal(model, i, j, p, t):
        if p == "a":
            m_p_ij = (
                -2 * pyo.value(model.line_R[i, j, p])["raa"],
                pyo.value(model.line_R[i, j, p])["rab"] - math.sqrt(3) * pyo.value(model.line_X[i, j, p])["xab"],
                pyo.value(model.line_R[i, j, p])["rac"] + math.sqrt(3) * pyo.value(model.line_X[i, j, p])["xac"],
            )
            m_q_ij = (
                -2 * pyo.value(model.line_X[i, j, p])["xaa"],
                pyo.value(model.line_X[i, j, p])["xab"] + math.sqrt(3) * pyo.value(model.line_R[i, j, p])["rab"],
                pyo.value(model.line_X[i, j, p])["xac"] - math.sqrt(3) * pyo.value(model.line_R[i, j, p])["rac"],
            )
        elif p == "b":
            m_p_ij = (
                pyo.value(model.line_R[i, j, p])["rab"] + math.sqrt(3) * pyo.value(model.line_X[i, j, p])["xab"],
                -2 * pyo.value(model.line_R[i, j, p])["rbb"],
                pyo.value(model.line_R[i, j, p])["rbc"] - math.sqrt(3) * pyo.value(model.line_X[i, j, p])["xbc"],
            )
            m_q_ij = (
                pyo.value(model.line_X[i, j, p])["xab"] - math.sqrt(3) * pyo.value(model.line_R[i, j, p])["rab"],
                -2 * pyo.value(model.line_X[i, j, p])["xbb"],
                pyo.value(model.line_X[i, j, p])["xbc"] + math.sqrt(3) * pyo.value(model.line_R[i, j, p])["rbc"],
            )
        elif p == "c":
            m_p_ij = (
                pyo.value(model.line_R[i, j, p])["rac"] - math.sqrt(3) * pyo.value(model.line_X[i, j, p])["xac"],
                pyo.value(model.line_R[i, j, p])["rbc"] + math.sqrt(3) * pyo.value(model.line_X[i, j, p])["xbc"],
                -2 * pyo.value(model.line_R[i, j, p])["rcc"],
            )
            m_q_ij = (
                pyo.value(model.line_X[i, j, p])["xac"] + math.sqrt(3) * pyo.value(model.line_R[i, j, p])["rac"],
                pyo.value(model.line_X[i, j, p])["xbc"] - math.sqrt(3) * pyo.value(model.line_R[i, j, p])["rbc"],
                -2 * pyo.value(model.line_X[i, j, p])["xcc"],
            )

        tmp = 0
        if (i, j, "a", t) in model.p_line_flow and not np.isnan(m_p_ij[0]):
            tmp += m_p_ij[0] * model.p_line_flow[i, j, "a", t]
        if (i, j, "b", t) in model.p_line_flow and not np.isnan(m_p_ij[1]):
            tmp += m_p_ij[1] * model.p_line_flow[i, j, "b", t]
        if (i, j, "c", t) in model.p_line_flow and not np.isnan(m_p_ij[2]):
            tmp += m_p_ij[2] * model.p_line_flow[i, j, "c", t]
        if (i, j, "a", t) in model.q_line_flow and not np.isnan(m_q_ij[0]):
            tmp += m_q_ij[0] * model.q_line_flow[i, j, "a", t]
        if (i, j, "b", t) in model.q_line_flow and not np.isnan(m_q_ij[1]):
            tmp += m_q_ij[1] * model.q_line_flow[i, j, "b", t]
        if (i, j, "c", t) in model.q_line_flow and not np.isnan(m_q_ij[2]):
            tmp += m_q_ij[2] * model.q_line_flow[i, j, "c", t]
        
        return tmp
    
    def voltage_drop_switch_lower_bound_rule(model, i, j, p, t):
        # considering the switch status, if the switch is open (0), the voltage drop is relaxed to a very large range, which means there is no relation between the voltage at bus i and bus j; 
        # otherwise, the voltage drop is the same as the original LinDistFlow model
        if (i, j, p) in model.switch and (i, j, p) not in model.regulator:
            tmp = voltage_drop_cal(model, i, j, p, t)
            # For switches, only enforce voltage relationship when switch is closed (status=1)
            return model.v_squared[j, p, t] - model.v_squared[i, p, t] - tmp - model.switch_state[i, j, p, time_dict_base2switch[t]] * M >= -M + -epsilon
        else:
            return pyo.Constraint.Skip
    model.cons_voltage_drop_switch_lower_bound = pyo.Constraint(
        model.switch, model.time, rule=voltage_drop_switch_lower_bound_rule,
        doc="""
        The lower bound of the voltage drop constraint at switch from bus i to bus j, phase p, time t in per unit.
        """
    )
    def voltage_drop_switch_upper_bound_rule(model, i, j, p, t):
        if (i, j, p) in model.switch and (i, j, p) not in model.regulator:
            tmp = voltage_drop_cal(model, i, j, p, t)
            return model.v_squared[j, p, t] - model.v_squared[i, p, t] - tmp + model.switch_state[i, j, p, time_dict_base2switch[t]] * M <= M + epsilon
        else:
            return pyo.Constraint.Skip
    model.cons_voltage_drop_switch_upper_bound = pyo.Constraint(
        model.switch, model.time, rule=voltage_drop_switch_upper_bound_rule,
        doc="""
        The upper bound of the voltage drop constraint at switch from bus i to bus j, phase p, time t in per unit.
        """
    )
    def voltage_line_rule(model, i, j, p, t):
        if (i, j, p) not in model.switch and (i, j, p) not in model.regulator:
            tmp = voltage_drop_cal(model, i, j, p, t)
            return model.v_squared[j, p, t] - model.v_squared[i, p, t] == tmp
        else:
            return pyo.Constraint.Skip
    model.cons_voltage_drop_line = pyo.Constraint(
        model.line, model.time, rule=voltage_line_rule,
        doc="""
        The voltage drop constraint at line from bus i to bus j, phase p, time t in per unit.
        
        Refer to the 3-phase LinDistFlow model (https://ieeexplore.ieee.org/document/7741261) for more details.
        """
    )


    if if_opt_reg_tap:
        # def regulator_tap_rule(model, i, j, p, t):
        #     return (
        #         model.regulator_tap_bounds[i, j, p][0],
        #         model.regulator_tap[i, j, p, t],
        #         model.regulator_tap_bounds[i, j, p][1]
        #     )
        
        # def regulator_tap_limited_rule(model, i, j, p, t):
        #     return (
        #         regulators[i, j, p][f"tap_{p}"] - 2,
        #         model.regulator_tap[i, j, p, t],
        #         regulators[i, j, p][f"tap_{p}"] + 2
        #     )
            
        # model.cons_regulator_tap = pyo.Constraint(
        #     model.regulator, model.time_reg, rule=regulator_tap_limited_rule,
        #     doc="""
        #     The tap position constraint at regulator from bus i to bus j, phase p, time t in per unit.
        #     """
        # )
        def voltage_regulator_rule(model, i, j, p, t):
            if (i, j, p) in model.regulator:
                return (
                    model.v_squared[j, p, t]
                    >= model.v_squared[i, p, t]
                    * (1 + model.regulator_tap[i, j, p, time_dict_base2reg[t]] * 0.00625)**2 - 1e-3
                )
            else:
                return pyo.Constraint.Skip
        model.voltage_regulator = pyo.Constraint(model.regulator, model.time, rule=voltage_regulator_rule)

        def voltage_regulator_rule_upper_bound(model, i, j, p, t):
            if (i, j, p) in model.regulator:
                return (
                    model.v_squared[j, p, t]
                    <= model.v_squared[i, p, t]
                    * (1 + model.regulator_tap[i, j, p, time_dict_base2reg[t]] * 0.00625)**2 + 1e-3
                )
            else:
                return pyo.Constraint.Skip
        model.voltage_regulator_upper_bound = pyo.Constraint(model.regulator, model.time, rule=voltage_regulator_rule_upper_bound)

        # delta_h = 0.00625
        # model.regulator_aux_h_min = pyo.Param(model.regulator, within=pyo.Any, initialize=lambda model, i, j, p: 1 + delta_h * model.regulator_tap_bounds[i, j, p][0])
        # model.regulator_aux_N = pyo.Param(model.regulator, within=pyo.Any, initialize=lambda model, i, j, p: model.regulator_tap_bounds[i, j, p][1] - model.regulator_tap_bounds[i, j, p][0])
        #  # Intermediate product variables
        # max_bits = max(int(model.regulator_aux_N[i, j, p]) for i, j, p in model.regulator).bit_length()
        # model.regulator_aux_max__N = pyo.RangeSet(0, max_bits - 1)  # binary digits: n = 0, ..., N
        # # Define binary decision variable λ_ij_n
        # model.regulator_aux_lambda_bin = pyo.Var(model.regulator, model.time_reg, model.regulator_aux_max__N, domain=pyo.Binary)
        # # Define constraint: ∑ 2^n * λ_ij_n ≤ D_ij
        # def binary_expansion_rule(model, i, j, p, t):
        #     if (i, j, p) in model.regulator:
        #         return sum(2**n * model.regulator_aux_lambda_bin[i, j, p, t, n] for n in model.regulator_aux_max__N) <= model.regulator_aux_N[i, j, p]
        #     else:
        #         return pyo.Constraint.Skip
        # model.binary_expansion_constraint = pyo.Constraint(model.regulator, model.time_reg, rule=binary_expansion_rule)
          
        # model.regulator_aux_m = pyo.Var(model.regulator, model.time, initialize=1)  # h * v_i
        # model.regulator_aux_x = pyo.Var(model.regulator, model.time, model.regulator_aux_max__N, initialize=1)  # λ_ij_n * v_i
        # model.regulator_aux_y = pyo.Var(model.regulator, model.time, model.regulator_aux_max__N, initialize=1)  # λ_ij_n * m

        # # Constraint: m = h * v_i
        # # h = h_min + delta_h * sum(2^n * lambda_n) --> m = h * v_i
        # # m = h_min * v_i + delta_h * sum(2^n * lambda_n * v_i)
        # def m_definition_rule(model, i, j, p, t):
        #         return model.regulator_aux_m[i, j, p, t] == model.regulator_aux_h_min[i, j, p] * model.v_squared[i, p, t] + delta_h * sum(2**n * model.regulator_aux_x[i, j, p, t, n] for n in model.regulator_aux_max__N)
        # model.m_def = pyo.Constraint(model.regulator, model.time, rule=m_definition_rule)

        # # Constraint: v_j = h * m
        # # v_i = h_min * m + delta_h * sum(2^n * lambda_n * m)
        # def vj_definition_rule(model, i, j, p, t):
        #     if (i, j, p) in model.regulator:
        #         return model.v_squared[j, p, t] == model.regulator_aux_h_min[i, j, p] * model.regulator_aux_m[i, j, p, t] + delta_h * sum(2**n * model.regulator_aux_y[i, j, p, t, n] for n in model.regulator_aux_max__N)
        #     else:
        #         return pyo.Constraint.Skip
        # model.vj_def = pyo.Constraint(model.regulator, model.time, rule=vj_definition_rule)

        # M_reg = 2

        # def vi_regulator_aux_x_lower_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.v_squared[i, p, t] - model.regulator_aux_x[i, j, p, t, n] >= 0
        #     else:
        #         return pyo.Constraint.Skip
        # model.vi_regulator_aux_x_lower_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=vi_regulator_aux_x_lower_bound_rule)

        # def vi_regulator_aux_x_upper_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.v_squared[i, p, t] - model.regulator_aux_x[i, j, p, t, n] <= (1 - model.regulator_aux_lambda_bin[i, j, p, time_dict_base2reg[t], n]) * M_reg
        #     else:
        #         return pyo.Constraint.Skip      
        # model.vi_regulator_aux_x_upper_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=vi_regulator_aux_x_upper_bound_rule)

        # def regulator_aux_x_lower_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_aux_x[i, j, p, t, n] >= 0
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_aux_x_lower_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=regulator_aux_x_lower_bound_rule)

        # def regulator_aux_x_upper_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_aux_x[i, j, p, t, n] <= model.regulator_aux_lambda_bin[i, j, p, time_dict_base2reg[t], n] * M_reg
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_aux_x_upper_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=regulator_aux_x_upper_bound_rule)


        # def regulator_aux_m_y_lower_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_aux_m[i, j, p, t] - model.regulator_aux_y[i, j, p, t, n] >= 0
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_aux_m_y_lower_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=regulator_aux_m_y_lower_bound_rule)

        # def regulator_aux_m_y_upper_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_aux_m[i, j, p, t] - model.regulator_aux_y[i, j, p, t, n] <= (1 - model.regulator_aux_lambda_bin[i, j, p, time_dict_base2reg[t], n]) * M_reg
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_aux_m_y_upper_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=regulator_aux_m_y_upper_bound_rule)

        # def regulator_aux_y_lower_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_aux_y[i, j, p, t, n] >= 0
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_aux_y_lower_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=regulator_aux_y_lower_bound_rule)

        # def regulator_aux_y_upper_bound_rule(model, i, j, p, t, n):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_aux_y[i, j, p, t, n] <= model.regulator_aux_lambda_bin[i, j, p, time_dict_base2reg[t], n] * M_reg
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_aux_y_upper_bound = pyo.Constraint(model.regulator, model.time, model.regulator_aux_max__N, rule=regulator_aux_y_upper_bound_rule)
        


        # def regulator_tap_calculation_rule(model, i, j, p, t):
        #     if (i, j, p) in model.regulator:
        #         return model.regulator_tap[i, j, p, t] == model.regulator_tap_bounds[i, j, p][0] + sum(2**n * model.regulator_aux_lambda_bin[i, j, p, t, n] for n in model.regulator_aux_max__N)
        #     else:
        #         return pyo.Constraint.Skip
        # model.regulator_tap_calculation = pyo.Constraint(model.regulator, model.time_reg, rule=regulator_tap_calculation_rule)
    
    else:
        def voltage_regulator_rule(model, i, j, p, t):
                return (
                    model.v_squared[j, p, t]
                    == model.v_squared[i, p, t]
                    * (1 + model.regulator_tap[i, j, p] * 0.00625) ** 2
                )
        model.voltage_regulator = pyo.Constraint(model.regulator, model.time, rule=voltage_regulator_rule)











        



    # TODO: Line rating constraints
    # def line_rating_rule(model, i, j, p, t):
    #     return pyo.Constraint.Skip

    # model.cons_line_rating = pyo.Constraint(
    #     model.line, model.time, rule=line_rating_rule
    # )

    if if_opt_Q:
        approx_side_k = 8  # number of linear segments over half circle
        model.approx_side = pyo.RangeSet(1, approx_side_k)
        # def bess_charge_linear_limit_rule(model, i, p, t, l):
        #     gamma = math.pi / approx_side_k
        #     angle = l * gamma
        #     cos_val = math.cos(angle)
        #     sin_val = math.sin(angle)
        #     s_max = model.bess_s_charge_bounds[i, p][1]
        #     return (-s_max, 
        #             cos_val * model.bess_charge_p[i, p, t] + sin_val * model.bess_charge_q[i, p, t], 
        #             s_max)
        

        # def bess_charge_limit_rule(model, i, p, t):
        #     return (
        #         0,
        #         model.bess_charge_p[i, p, t] ** 2 + model.bess_charge_q[i, p, t] ** 2,
        #         pyo.value(model.bess_s_charge_bounds[i, p])[1] ** 2,
        #     )
        

        # model.cons_bess_charge_limit = pyo.Constraint(
        #     model.bess, model.time, model.approx_side, rule=bess_charge_linear_limit_rule,
        #     doc="""
        #     The charge output limit constraint at bess i, phase p, time t in per unit.
        #     """
        # )

        # def bess_discharge_linear_limit_rule(model, i, p, t, l):
        #     gamma = math.pi / approx_side_k
        #     angle = l * gamma
        #     cos_val = math.cos(angle)
        #     sin_val = math.sin(angle)
        #     s_max = model.bess_s_discharge_bounds[i, p][1]
        #     return (-s_max, 
        #             cos_val * model.bess_discharge_p[i, p, t] + sin_val * model.bess_discharge_q[i, p, t], 
        #             s_max)

        # def bess_discharge_limit_rule(model, i, p, t):
        #     return (
        #         0,
        #         model.bess_discharge_p[i, p, t] ** 2 + model.bess_discharge_q[i, p, t] ** 2,
        #         pyo.value(model.bess_s_discharge_bounds[i, p])[1] ** 2,
        #     )

        # model.cons_bess_discharge_limit = pyo.Constraint(
        #     model.bess, model.time, model.approx_side, rule=bess_discharge_linear_limit_rule,
        #     doc="""
        #     The discharge output limit constraint at bess i, phase p, time t in per unit.
        #     """
        # )
        
        def bess_limit_linear_rule(model, i, p, t, l):
            gamma = math.pi / approx_side_k
            angle = l * gamma
            cos_val = math.cos(angle)
            sin_val = math.sin(angle)
            s_max = pyo.value(model.bess_s_bounds[i, p])[1]
            return (
                -1 * s_max,
                cos_val * model.bess_charge_p[i, p, t] + sin_val * model.bess_charge_q[i, p, t] + cos_val * model.bess_discharge_p[i, p, t] + sin_val * model.bess_discharge_q[i, p, t],
                s_max
            )

        def bess_limit_rule(model, i, p, t):
            return (
                0,
                model.bess_charge_p[i, p, t] ** 2 + model.bess_charge_q[i, p, t] ** 2 + model.bess_discharge_p[i, p, t] ** 2 + model.bess_discharge_q[i, p, t] ** 2,
                pyo.value(model.bess_s_bounds[i, p])[1] ** 2,
            )

        model.cons_bess_limit = pyo.Constraint(
            model.bess, model.time, model.approx_side, rule=bess_limit_linear_rule,
            doc="""
            The bess output limit constraint at bess i, phase p, time t in per unit.
            """
        )

        def bess_q_charge_binary_rule(model, i, p, t):
            return (
                model.bess_charge_q[i, p, t]
                <= model.bess_charge_decision_q[i, p, t] * pyo.value(model.bess_q_charge_bounds[i, p])[1]
            )

        model.cons_bess_q_charge_binary = pyo.Constraint(
            model.bess, model.time, rule=bess_q_charge_binary_rule,
            doc="""
            The reactive power charging limit constraint at bess i, phase p, time t in per unit.
            """
        )

        def bess_q_discharge_binary_rule(model, i, p, t):
            return (
                model.bess_discharge_q[i, p, t]
                <= (1 - model.bess_charge_decision_q[i, p, t]) * pyo.value(model.bess_q_discharge_bounds[i, p])[1]
            )

        model.cons_bess_q_discharge_binary = pyo.Constraint(
            model.bess, model.time, rule=bess_q_discharge_binary_rule,
            doc="""
            The reactive power discharging limit constraint at bess i, phase p, time t in per unit.
            """
        )

    def bess_p_charge_binary_rule(model, i, p, t):
        return (
            model.bess_charge_p[i, p, t]
            <= model.bess_charge_decision_p[i, p, t] * pyo.value(model.bess_p_charge_bounds[i, p])[1]
        )

    model.cons_bess_p_charge_binary = pyo.Constraint(
        model.bess, model.time, rule=bess_p_charge_binary_rule,
        doc="""
        The real power charging limit constraint at bess i, phase p, time t in per unit.
        """
    )
    
    def bess_p_discharge_binary_rule(model, i, p, t):
        return (
            model.bess_discharge_p[i, p, t]
            <= (1 - model.bess_charge_decision_p[i, p, t]) * pyo.value(model.bess_p_discharge_bounds[i, p])[1]
        )

    model.cons_bess_p_discharge_binary = pyo.Constraint(
        model.bess, model.time, rule=bess_p_discharge_binary_rule,
        doc="""
        The real power discharging limit constraint at bess i, phase p, time t in per unit.
        """
    )
    
    def bess_soc_init_rule(model, i, p, t):
        if t == model.time.first():
            return model.bess_soc[i, p, t] == model.bess_soc_init[i, p]
        else:
            return pyo.Constraint.Skip

    model.cons_bess_soc_init = pyo.Constraint(
        model.bess, model.time, rule=bess_soc_init_rule,
        doc="""
        The initial state of charge constraint at bess i, phase p, time t in per unit.
        
        The initial state of charge of the battery at first time interval should be provided and fixed.
        """
    )

    def bess_soc_rule(model, i, p, t):
        return (
            model.bess_soc[i, p, t + 1]
            == model.bess_soc[i, p, t] + (
                + model.bess_charge_p[i, p, t] * model.bess_charge_efficiency[i, p]
                - model.bess_discharge_p[i, p, t] / model.bess_discharge_efficiency[i, p]
            )
            / model.bess_capacity[i, p]
        )

    model.cons_bess_soc = pyo.Constraint(
        model.bess, model.time, rule=bess_soc_rule,
        doc="""
        The state of charge constraint at bess i, phase p, time t in per unit. 
        
        Beside the initial state of charge, the state of charge of the battery at each time interval should be constrained by the battery capacity.
        
        Which is formulated as:
        
        :math:`soc[t+1] = soc[t] + (P_{charge}[t] * efficiency - P_{discharge}[t] / efficiency) / bess\_capacity`
        """
    )

    energy_cost_weight = obj_weights.get('energy_cost', 1)
    voltage_violation_weight = obj_weights.get('voltage_violation', 1)

    def exp_energy_cost(model):
        energy_cost = sum(
            model.slack_p[i, p, t] * model.grid_unit_price[t] / 1e6 * s_base
            for i, p in model.slack
            for t in model.time
        )
        return energy_cost * energy_cost_weight

    model.exp_energy_cost = pyo.Expression(rule=exp_energy_cost)

    def exp_power_loss(model):
        line_loss = 0
        _lines = {(line_key[0], line_key[1]): line_value for line_key, line_value in lines.items()}
        for line_key, line_value in _lines.items():
            for t in model.time:
                phases = line_value['phases']

                ## calculation method 1:
                # if 'a' in phases:
                #     line_loss += line_value['raa'] * model.p_line_flow[line_key[0], line_key[1], 'a', t] ** 2
                # if 'b' in phases:
                #     line_loss += line_value['rbb'] * model.p_line_flow[line_key[0], line_key[1], 'b', t] ** 2
                # if 'c' in phases:
                #     line_loss += line_value['rcc'] * model.p_line_flow[line_key[0], line_key[1], 'c', t] ** 2
                # if 'a' in phases and 'b' in phases and not np.isnan(line_value['rab']):
                #     line_loss += 2 * line_value['rab'] * model.p_line_flow[line_key[0], line_key[1], 'a', t] * \
                #                  model.p_line_flow[line_key[0], line_key[1], 'b', t]
                # if 'a' in phases and 'c' in phases and not np.isnan(line_value['rac']):
                #     line_loss += 2 * line_value['rac'] * model.p_line_flow[line_key[0], line_key[1], 'a', t] * \
                #                  model.p_line_flow[line_key[0], line_key[1], 'c', t]
                # if 'b' in phases and 'c' in phases and not np.isnan(line_value['rbc']):
                #     line_loss += 2 * line_value['rbc'] * model.p_line_flow[line_key[0], line_key[1], 'b', t] * \
                #                  model.p_line_flow[line_key[0], line_key[1], 'c', t]

                ## calculation method 2:
                # from_bus = line_key[0]
                # to_bus = line_key[1]
                # i_a = 0
                # i_b = 0
                # i_c = 0
                # line_loss_a = 0
                # line_loss_b = 0
                # line_loss_c = 0
                # if 'a' in phases:
                #     v_i_a = model.v_squared[from_bus, 'a', t]**0.5
                #     v_j_a = model.v_squared[to_bus, 'a', t]**0.5
                #
                #     if line_value['raa'] != 0 and not np.isnan(line_value['raa']):
                #         i_a += (v_i_a - v_j_a) / line_value['raa']
                #     if line_value['rab'] != 0 and not np.isnan(line_value['rab']):
                #         i_b += (v_i_a - v_j_a) / line_value['rab']
                #     if line_value['rac'] != 0 and not np.isnan(line_value['rac']):
                #         i_c += (v_i_a - v_j_a) / line_value['rac']
                #
                # if 'b' in phases:
                #     v_i_b = model.v_squared[from_bus, 'b', t] ** 0.5
                #     v_j_b = model.v_squared[to_bus, 'b', t] ** 0.5
                #
                #     if line_value['rbb'] != 0 and not np.isnan(line_value['rbb']):
                #         i_b += (v_i_b - v_j_b) / line_value['rbb']
                #     if line_value['rab'] != 0 and not np.isnan(line_value['rab']):
                #         i_a += (v_i_b - v_j_b) / line_value['rab']
                #     if line_value['rbc'] != 0 and not np.isnan(line_value['rbc']):
                #         i_c += (v_i_b - v_j_b) / line_value['rbc']
                #
                # if 'c' in phases:
                #     v_i_c = model.v_squared[from_bus, 'c', t] ** 0.5
                #     v_j_c = model.v_squared[to_bus, 'c', t] ** 0.5
                #
                #     if line_value['rcc'] != 0 and not np.isnan(line_value['rcc']):
                #         i_c += (v_i_c - v_j_c) / line_value['rcc']
                #     if line_value['rac'] != 0 and not np.isnan(line_value['rac']):
                #         i_a += (v_i_c - v_j_c) / line_value['rac']
                #     if line_value['rbc'] != 0 and not np.isnan(line_value['rbc']):
                #         i_b += (v_i_c - v_j_c) / line_value['rbc']
                #
                # if 'a' in phases:
                #     line_loss_a += i_a ** 2 * line_value['raa']
                # if 'b' in phases:
                #     line_loss_b += i_b ** 2 * line_value['rbb']
                # if 'c' in phases:
                #     line_loss_c += i_c ** 2 * line_value['rcc']
                # line_loss += line_loss_a + line_loss_b + line_loss_c

                ## calculation method 3:
                from_bus = line_key[0]
                to_bus = line_key[1]
                line_loss_a = 0
                line_loss_b = 0
                line_loss_c = 0
                if 'a' in phases:
                    i_squared_a = (model.p_line_flow[from_bus, to_bus, 'a', t] ** 2 + model.q_line_flow[from_bus, to_bus, 'a', t] ** 2) / (model.v_squared[from_bus, 'a', t] ** 0.5)
                    line_loss_a += i_squared_a * line_value['raa']
                if 'b' in phases:
                    i_squared_b = (model.p_line_flow[from_bus, to_bus, 'b', t] ** 2 + model.q_line_flow[from_bus, to_bus, 'b', t] ** 2) / (model.v_squared[from_bus, 'b', t] ** 0.5)
                    line_loss_b += i_squared_b * line_value['rbb']
                if 'c' in phases:
                    i_squared_c = (model.p_line_flow[from_bus, to_bus, 'c', t] ** 2 + model.q_line_flow[from_bus, to_bus, 'c', t] ** 2) / (model.v_squared[from_bus, 'c', t] ** 0.5)
                    line_loss_c += i_squared_c * line_value['rcc']
                line_loss += line_loss_a + line_loss_b + line_loss_c
        return line_loss

    model.exp_power_loss = pyo.Expression(rule=exp_power_loss)

    def exp_voltage_deviation(model):
        voltage_deviation = sum(
            (model.v_squared[i, p, t] - 1) ** 2
            for i, p in model.bus
            for t in model.time
        )
        # return voltage_deviation * 100
        return voltage_deviation * voltage_violation_weight


    model.exp_voltage_deviation = pyo.Expression(rule=exp_voltage_deviation)

    # Objective: minimize cost, line loss and voltage deviation
    def obj_rule(model):
        # exp_line_loss = 0
        # exp_voltage_deviation = 0
        # exp_energy_cost = 0
        return model.exp_energy_cost + model.exp_voltage_deviation
        # return model.exp_voltage_deviation
        # return 0

    model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize,
        doc="""
        The objective function to minimize.
        
        In this model, the objective function includes the cost of energy reflected by the slack bus, line loss and voltage deviation (deviation from 1 per unit).
        """
    )

    if if_opt_QV_curve:
        TransformationFactory("gdp.bigm").apply_to(model, bigM=2)


    return model