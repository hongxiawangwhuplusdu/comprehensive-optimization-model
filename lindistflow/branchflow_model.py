import numpy as np
import pyomo.environ as pyo
import networkx as nx
import math
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def branchflow_multi_phase_model(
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
    grid_unit_price_profiles=None,
    load_profiles=None,
    gen_profiles=None,
    gen_pq_bounds_ratio=0.8,
    s_base=1000000,
    time_interval='hour',
    plot_network=False,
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

    grid_unit_price_profiles : dict, optional, default is None
        Containing the grid unit price (LMP) at different time intervals for period optimization.

    gen_pq_bounds_ratio : float, optional, default is 0.8
        The ratio of the maximum reactive power to the maximum real power for the generators.

    s_base : float, optional, default is 1000000
        The base power for the system (in MVA).

    time_interval : str, optional, default is 'hour'
        The time interval for the data, e.g., 'hour', 'quarter', 'fifteen_minute'. This is used for documentation purposes only.

    plot_network : bool, optional, default is False
        If True, plots the distribution network. (Not yet implemented.)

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

    if grid_unit_price_profiles is None:
        grid_unit_price_profiles = 20   # if no grid unit price profiles, assume constant price of 20 $/MWh

    if load_profiles is None:
        load_profiles = 1.0 # if no load profiles, assume scalar load of 1.0
    
    if gen_profiles is None:
        gen_profiles = 1.0 # if no gen profiles, assume scalar gen of 1.0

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
    # model.phase = pyo.Set(initialize=["a", "b", "c"])
    model.time = pyo.Set(initialize=time, doc="Time for period optimization.")
    model.bess_soc_time = pyo.Set(initialize=bess_soc_time, doc="Time for battery energy storage system (BESS) soc, will be one more time interval than `time`.")
    model.line = pyo.Set(initialize=list(lines.keys()), dimen=3, doc="Line.")
    model.transformer = pyo.Set(initialize=list(transformers.keys()), dimen=3, doc="Transformer.")
    model.regulator = pyo.Set(initialize=list(regulators.keys()), dimen=3, doc="Regulator.")
    model.bess = pyo.Set(initialize=list(bess_buses.keys()), dimen=2, doc="Battery energy storage system (BESS).")

    # Parameters
    model.grid_unit_price = pyo.Param(
        model.time,
        within=pyo.Reals,
        initialize=lambda model, t: grid_unit_price_profiles.get(t, 20) if isinstance(grid_unit_price_profiles, dict) else grid_unit_price_profiles,
        doc="""
        The grid unit price (LMP) in $/MWh at different time intervals for period optimization.
        """
    )
    
    if isinstance(load_profiles, dict):
        model.load_p = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'pl_{p}', 0),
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
            - cap_buses.get((i, p), {}).get("q" + p, 0),
            doc="""
            The reactive power load at bus i, phase p, time t in per unit. The capacitor is modeled as negative reactive load and subtracted from the load.
            """
        )
    else:
        model.load_p = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_buses.get((i, p), {}).get("pl_" + p, 0),
            doc="""
            The real power load at bus i, phase p, time t in per unit.
            """
        )
        model.load_q = pyo.Param(
            model.bus,
            model.time,
            within=pyo.Reals,
            initialize=lambda model, i, p, t: load_buses.get((i, p), {}).get("ql_" + p, 0)
            - cap_buses.get((i, p), {}).get("q" + p, 0),
            doc="""
            The reactive power load at bus i, phase p, time t in per unit. The capacitor is modeled as negative reactive load and subtracted from the load.
            """
        )

    model.line_rating = pyo.Param(
        model.line,
        within=pyo.Any,
        initialize=lambda model, i, j, p: lines[i, j, p][f"p{p}_max"],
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
    model.regulator_ratio = pyo.Param(
        model.regulator,
        domain=pyo.Any,
        initialize=lambda model, i, j, p: {
            "ratio_a": regulators[i, j, p]["ratio_a"],
            "ratio_b": regulators[i, j, p]["ratio_b"],
            "ratio_c": regulators[i, j, p]["ratio_c"],
        },
        doc="""
        The ratio of the transformer from bus i to bus j, phase p in per unit.

        - ratio_a: ratio for phase a, equals to :math:`v_i / v_j`
        - ratio_b: ratio for phase b, equals to :math:`v_i / v_j`
        - ratio_c: ratio for phase c, equals to :math:`v_i / v_j`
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
            doc="""
            The real power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
        model.gen_q_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'q{p}_min', 0),
                gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'q{p}_max', gen_pq_bounds_ratio * gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f'p{p}_max', 0)),
            ),
            doc="""
            The reactive power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
        model.gen_s_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f's{p}_min', 0),
                gen_profiles.get(i, {}).get(p, {}).get(t, {}).get(f's{p}_max', 0),
            ),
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
            doc="""
            The real power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )
        model.gen_q_bounds = pyo.Param(
            model.gen,
            model.time,
            within=pyo.Any,
            initialize=lambda model, i, p, t: (
                gen_buses.get((i, p), {}).get("q" + p + "_min", 0),
                gen_buses.get((i, p), {}).get("q" + p + "_max", gen_pq_bounds_ratio * gen_buses.get((i, p), {}).get("p" + p + "_max", 0)),
            ),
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
            doc="""
            The apparent power generation bounds (min, max) for optimization at bus i, phase p, time t in per unit.
            """
        )

    model.bess_soc_init = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get("soc_init", 0.5),
        doc="""
        The initial state of charge of the battery at bus i, phase p in per unit.
        """
    )

    model.bess_capacity = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get("capacity_" + p, 0),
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
        doc="""
        The real power charging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    # model.bess_q_charge_bounds = pyo.Param(
    #     model.bess,
    #     within=pyo.Any,
    #     initialize=lambda model, i, p: (
    #         bess_buses.get((i, p), {}).get("q" + p + "_charge_min", 0),
    #         bess_buses.get((i, p), {}).get("q" + p + "_charge_max", 0),
    #     ),
    # )

    model.bess_charge_efficiency = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get(
            "charge_efficiency", 0
        ),
        doc="""
        The charging efficiency of the battery at bus i, phase p in per unit.
        """
    )

    model.bess_p_discharge_bounds = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: (
            bess_buses.get((i, p), {}).get("p" + p + "_discharge_min", 0),
            bess_buses.get((i, p), {}).get("p" + p + "_discharge_max", 0),
        ),
        doc="""
        The real power discharging bounds (min, max) for optimization at bus i, phase p in per unit.
        """
    )

    # model.bess_q_discharge_bounds = pyo.Param(
    #     model.bess,
    #     within=pyo.Any,
    #     initialize=lambda model, i, p: (
    #         bess_buses.get((i, p), {}).get("q" + p + "_discharge_min", 0),
    #         bess_buses.get((i, p), {}).get("q" + p + "_discharge_max", 0),
    #     ),
    # )

    model.bess_discharge_efficiency = pyo.Param(
        model.bess,
        within=pyo.Any,
        initialize=lambda model, i, p: bess_buses.get((i, p), {}).get(
            "discharge_efficiency", 0
        ),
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
        bounds=lambda model, i, p, t: model.gen_p_bounds[i, p, t],
        doc="""
        The real power generation for dispatch after optimization at generator i, phase p, time t in per unit.
        """
    )

    model.gen_q = pyo.Var(
        model.gen,
        model.time,
        within=pyo.Reals,
        bounds=lambda model, i, p, t: model.gen_q_bounds[i, p, t],
        doc="""
        The reactive power generation for dispatch after optimization at generator i, phase p, time t in per unit.
        """
    )

    model.bess_charge = pyo.Var(
        model.bess,
        model.time,
        within=pyo.Binary,
        doc="""
        The binary variable for charging status of the battery at bess i, phase p, time t.
        """
    )

    model.bess_charge_p = pyo.Var(
        model.bess,
        model.time,
        within=pyo.Reals,
        bounds=lambda model, i, p, t: model.bess_p_charge_bounds[i, p],
        doc="""
        The real power charging for dispatch after optimization at bess i, phase p, time t in per unit.
        """
    )

    # model.bess_charge_q = pyo.Var(
    #     model.bess,
    #     model.time,
    #     within=pyo.Reals,
    #     bounds=lambda model, i, p, t: model.bess_q_charge_bounds[i, p],
    # )

    model.bess_discharge_p = pyo.Var(
        model.bess,
        model.time,
        within=pyo.Reals,
        bounds=lambda model, i, p, t: model.bess_p_discharge_bounds[i, p],
        doc="""
        The real power discharging for dispatch after optimization at bess i, phase p, time t in per unit.
        """
    )

    # model.bess_discharge_q = pyo.Var(
    #     model.bess,
    #     model.time,
    #     within=pyo.Reals,
    #     bounds=lambda model, i, p, t: model.bess_q_discharge_bounds[i, p],
    # )

    model.bess_soc = pyo.Var(
        model.bess,
        model.bess_soc_time,
        within=pyo.Reals,
        bounds=lambda model, i, p, t: model.bess_soc_bounds[i, p],
        initialize=lambda model, i, p, t: model.bess_soc_init[i, p],
        doc="""
        The state of charge of the battery at bess i, phase p, time t in per unit.
        """
    )

    model.v_mag = pyo.Var(
        model.bus,
        model.time,
        within=pyo.NonNegativeReals,
        bounds=lambda model, i, p, t: model.bus_v_squared_bounds[i, p],
        initialize=1.0,
        doc="""
        The voltage magnitude for optimization at bus i, phase p, time t in per unit.
        """
    )
    model.v_theta = pyo.Var(
        model.bus,
        model.time,
        within=pyo.Reals,
        initialize=0,
        doc="""
        The voltage angle for optimization at bus i, phase p, time t in radian.
        """
    )

    model.i_mag_line_flow = pyo.Var(
        model.line, model.time, within=pyo.Reals, initialize=0,
        doc="""
        The current magnitude at line from bus i to bus j, phase p, time t in per unit.
        """
    )
    model.i_theta_line_flow = pyo.Var(
        model.line, model.time, within=pyo.Reals, initialize=0,
        doc="""
        The current angle at line from bus i to bus j, phase p, time t in radian.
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

    # Power balance constraints considering the line losses
    def active_power_balance_rule(model, i, p, t):
        flag = False
        gen_p = 0
        if (i, p) in model.slack:
            gen_p += model.slack_p[i, p, t]
        if (i, p) in model.gen:
            gen_p += model.gen_p[i, p, t]
        if (i, p) in model.bess:
            gen_p += model.bess_discharge_p[i, p, t]
        incoming = 0
        outgoing = 0
        for k, l, _p in model.line:
            if _p == p:
                if l == i:
                    incoming += model.p_line_flow[k, l, p, t] 
                    - (
                      model.v_mag[k, p, t] * pyo.cos(model.v_theta[k, p, t] + model.i_theta_line_flow[k, l, p, t])
                      - model.v_mag[l, p, t] * pyo.cos(model.v_theta[l, p, t] + model.i_theta_line_flow[k, l, p, t])
                    ) * model.i_mag_line_flow[k, l, p, t]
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
        incoming = 0
        outgoing = 0
        for k, l, _p in model.line:
            if _p == p:
                if l == i:
                    incoming += model.q_line_flow[k, l, p, t]
                    - (
                      model.v_mag[k, p, t] * pyo.sin(model.v_theta[k, p, t] + model.i_theta_line_flow[k, l, p, t])
                      - model.v_mag[l, p, t] * pyo.sin(model.v_theta[l, p, t] + model.i_theta_line_flow[k, l, p, t])
                    ) * model.i_mag_line_flow[k, l, p, t]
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

    def voltage_drop_rule_real(model, i, j, p, t): # ohm's law
        voltage_drop_real = 0
        raa = model.line_R[i, j, p]["raa"]
        rab = model.line_R[i, j, p]["rab"]
        rac = model.line_R[i, j, p]["rac"]
        rbb = model.line_R[i, j, p]["rbb"]
        rbc = model.line_R[i, j, p]["rbc"]
        rcc = model.line_R[i, j, p]["rcc"]
        xaa = model.line_X[i, j, p]["xaa"]
        xab = model.line_X[i, j, p]["xab"]
        xac = model.line_X[i, j, p]["xac"]
        xbb = model.line_X[i, j, p]["xbb"]
        xbc = model.line_X[i, j, p]["xbc"]
        xcc = model.line_X[i, j, p]["xcc"]

        if p == "a":
            if not np.isnan(raa) and not np.isnan(xaa):
                voltage_drop_real += (raa * pyo.cos(model.i_theta_line_flow[i, j, "a", t]) - xaa * pyo.sin(model.i_theta_line_flow[i, j, "a", t])) * model.i_mag_line_flow[i, j, "a", t]
            if not np.isnan(rab) and not np.isnan(xab):
                voltage_drop_real += (rab * pyo.cos(model.i_theta_line_flow[i, j, "b", t]) - xab * pyo.sin(model.i_theta_line_flow[i, j, "b", t])) * model.i_mag_line_flow[i, j, "b", t]
            if not np.isnan(rac) and not np.isnan(xac):
                voltage_drop_real += (rac * pyo.cos(model.i_theta_line_flow[i, j, "c", t]) - xac * pyo.sin(model.i_theta_line_flow[i, j, "c", t])) * model.i_mag_line_flow[i, j, "c", t]
        elif p == "b":
            if not np.isnan(rab) and not np.isnan(xab):
                voltage_drop_real += (rab * pyo.cos(model.i_theta_line_flow[i, j, "a", t]) - xab * pyo.sin(model.i_theta_line_flow[i, j, "a", t])) * model.i_mag_line_flow[i, j, "a", t]
            if not np.isnan(rbb) and not np.isnan(xbb):
                voltage_drop_real += (rbb * pyo.cos(model.i_theta_line_flow[i, j, "b", t]) - xbb * pyo.sin(model.i_theta_line_flow[i, j, "b", t])) * model.i_mag_line_flow[i, j, "b", t]
            if not np.isnan(rbc) and not np.isnan(xbc):
                voltage_drop_real += (rbc * pyo.cos(model.i_theta_line_flow[i, j, "c", t]) - xbc * pyo.sin(model.i_theta_line_flow[i, j, "c", t])) * model.i_mag_line_flow[i, j, "c", t]
        elif p == "c":
            if not np.isnan(rac) and not np.isnan(xac):
                voltage_drop_real += (rac * pyo.cos(model.i_theta_line_flow[i, j, "a", t]) - xac * pyo.sin(model.i_theta_line_flow[i, j, "a", t])) * model.i_mag_line_flow[i, j, "a", t]
            if not np.isnan(rbc) and not np.isnan(xbc):
                voltage_drop_real += (rbc * pyo.cos(model.i_theta_line_flow[i, j, "b", t]) - xbc * pyo.sin(model.i_theta_line_flow[i, j, "b", t])) * model.i_mag_line_flow[i, j, "b", t]
            if not np.isnan(rcc) and not np.isnan(xcc):
                voltage_drop_real += (rcc * pyo.cos(model.i_theta_line_flow[i, j, "c", t]) - xcc * pyo.sin(model.i_theta_line_flow[i, j, "c", t])) * model.i_mag_line_flow[i, j, "c", t]

        
        return model.v_mag[i, p, t] * pyo.cos(model.v_theta[i, p, t]) \
                - model.v_mag[j, p, t] * pyo.cos(model.v_theta[j, p, t]) \
                == voltage_drop_real

    model.cons_voltage_drop_real = pyo.Constraint(
        model.line, model.time, rule=voltage_drop_rule_real,
        doc="""
        The voltage drop real part constraint at line from bus i to bus j, phase p, time t in per unit.
        
        Refer to the 3-phase LinDistFlow model (https://ieeexplore.ieee.org/document/7741261) for more details.
        """
    )

    def voltage_drop_rule_imag(model, i, j, p, t): # ohm's law
        voltage_drop_imag = 0
        raa = model.line_R[i, j, p]["raa"]
        rab = model.line_R[i, j, p]["rab"]
        rac = model.line_R[i, j, p]["rac"]
        rbb = model.line_R[i, j, p]["rbb"]
        rbc = model.line_R[i, j, p]["rbc"]
        rcc = model.line_R[i, j, p]["rcc"]
        xaa = model.line_X[i, j, p]["xaa"]
        xab = model.line_X[i, j, p]["xab"]
        xac = model.line_X[i, j, p]["xac"]
        xbb = model.line_X[i, j, p]["xbb"]
        xbc = model.line_X[i, j, p]["xbc"]
        xcc = model.line_X[i, j, p]["xcc"]

        if (i, j, "a", t) in model.i_mag_line_flow:
            ia = model.i_mag_line_flow[i, j, "a", t]
        else:
            ia = 0
        if (i, j, "b", t) in model.i_mag_line_flow:
            ib = model.i_mag_line_flow[i, j, "b", t]
        else:
            ib = 0
        if (i, j, "c", t) in model.i_mag_line_flow:
            ic = model.i_mag_line_flow[i, j, "c", t]
        else:
            ic = 0
        if (i, j, "a", t) in model.i_theta_line_flow:
            ia_theta = model.i_theta_line_flow[i, j, "a", t]
        else:
            ia_theta = 0
        if (i, j, "b", t) in model.i_theta_line_flow:
            ib_theta = model.i_theta_line_flow[i, j, "b", t]
        else:
            ib_theta = 0
        if (i, j, "c", t) in model.i_theta_line_flow:
            ic_theta = model.i_theta_line_flow[i, j, "c", t]
        else:
            ic_theta = 0

        if np.isnan(raa):
            raa = 0
        if np.isnan(rab):
            rab = 0
        if np.isnan(rac):
            rac = 0
        if np.isnan(rbb):
            rbb = 0
        if np.isnan(rbc):
            rbc = 0
        if np.isnan(rcc):
            rcc = 0
        if np.isnan(xaa):
            xaa = 0
        if np.isnan(xab):
            xab = 0
        if np.isnan(xac):
            xac = 0
        if np.isnan(xbb):
            xbb = 0
        if np.isnan(xbc):
            xbc = 0
        if np.isnan(xcc):
            xcc = 0
        
        if (i, j, p) in model.regulator:
            return (
                model.v_mag[j, p, t]
                == model.v_mag[i, p, t]
                * model.regulator_ratio[i, j, p]["ratio_"+p]
            )

        if p == "a":
            if not np.isnan(raa) and not np.isnan(xaa):
                voltage_drop_imag += (raa * pyo.sin(ia_theta) + xaa * pyo.cos(ia_theta)) * ia
            if not np.isnan(rab) and not np.isnan(xab):
                voltage_drop_imag += (rab * pyo.sin(ib_theta) + xab * pyo.cos(ib_theta)) * ib
            if not np.isnan(rac) and not np.isnan(xac):
                voltage_drop_imag += (rac * pyo.sin(ic_theta) + xac * pyo.cos(ic_theta)) * ic
        elif p == "b":
            if not np.isnan(rab) and not np.isnan(xab):
                voltage_drop_imag += (rab * pyo.sin(ia_theta) + xab * pyo.cos(ia_theta)) * ia
            if not np.isnan(rbb) and not np.isnan(xbb):
                voltage_drop_imag += (rbb * pyo.sin(ib_theta) + xbb * pyo.cos(ib_theta)) * ib
            if not np.isnan(rbc) and not np.isnan(xbc):
                voltage_drop_imag += (rbc * pyo.sin(ic_theta) + xbc * pyo.cos(ic_theta)) * ic
        elif p == "c":
            if not np.isnan(rac) and not np.isnan(xac):
                voltage_drop_imag += (rac * pyo.sin(ia_theta) + xac * pyo.cos(ia_theta)) * ia
            if not np.isnan(rcc) and not np.isnan(xcc):
                voltage_drop_imag += (rcc * pyo.sin(ib_theta) + xcc * pyo.cos(ib_theta)) * ib
            if not np.isnan(rbc) and not np.isnan(xbc):
                voltage_drop_imag += (rbc * pyo.sin(ic_theta) + xbc * pyo.cos(ic_theta)) * ic
        
        return model.v_mag[i, p, t] * pyo.sin(model.v_theta[i, p, t]) \
                - model.v_mag[j, p, t] * pyo.sin(model.v_theta[j, p, t]) \
                == voltage_drop_imag

    model.cons_voltage_drop_imag = pyo.Constraint(
        model.line, model.time, rule=voltage_drop_rule_imag,
        doc="""
        The voltage drop imaginary part constraint at line from bus i to bus j, phase p, time t in per unit.
        
        Refer to the 3-phase LinDistFlow model (https://ieeexplore.ieee.org/document/7741261) for more details.
        """
    )

    def line_flow_rule_real(model, i, j, p, t):
        return model.p_line_flow[i, j, p, t] \
                == model.v_mag[i, p, t] * model.i_mag_line_flow[i, j, p, t] \
                * pyo.cos(model.v_theta[i, p, t] - model.i_theta_line_flow[i, j, p, t])

    model.cons_line_flow_real = pyo.Constraint(
        model.line, model.time, rule=line_flow_rule_real,
        doc="""
        The line flow real part constraint at line from bus i to bus j, phase p, time t in per unit.
        """
    )

    def line_flow_rule_imag(model, i, j, p, t):
        return model.q_line_flow[i, j, p, t] \
                == model.v_mag[i, p, t] * model.i_mag_line_flow[i, j, p, t] \
                * pyo.sin(model.v_theta[i, p, t] - model.i_theta_line_flow[i, j, p, t])

    model.cons_line_flow_imag = pyo.Constraint(
        model.line, model.time, rule=line_flow_rule_imag,
        doc="""
        The line flow imaginary part constraint at line from bus i to bus j, phase p, time t in per unit.
        """
    )

    # TODO: Line rating constraints
    # def line_rating_rule(model, i, j, p, t):
    #     return pyo.Constraint.Skip

    # model.cons_line_rating = pyo.Constraint(
    #     model.line, model.time, rule=line_rating_rule
    # )

    def der_limit_rule(model, i, p, t):
        return (
            0,
            model.gen_p[i, p, t] ** 2 + model.gen_q[i, p, t] ** 2,
            model.gen_s_bounds[i, p, t][1] ** 2,
        )

    model.cons_der_limit = pyo.Constraint(
        model.gen, model.time, rule=der_limit_rule,
        doc="""
        The output limit constraint at generator i, phase p, time t in per unit.
        """
    )

    def bess_p_charge_binary_rule(model, i, p, t):
        return (
            model.bess_charge_p[i, p, t]
            <= model.bess_charge[i, p, t] * model.bess_p_charge_bounds[i, p][1]
        )

    model.cons_bess_p_charge_binary = pyo.Constraint(
        model.bess, model.time, rule=bess_p_charge_binary_rule,
        doc="""
        The real power charging limit constraint at bess i, phase p, time t in per unit.
        """
    )

    # def bess_q_charge_binary_rule(model, i, p, t):
    #     return (
    #         model.bess_charge_q[i, p, t]
    #         <= model.bess_charge[i, p, t] * model.bess_q_charge_bounds[i, p][1]
    #     )

    # model.cons_bess_q_charge_binary = pyo.Constraint(
    #     model.bess, model.time, rule=bess_q_charge_binary_rule
    # )
    
    def bess_p_discharge_binary_rule(model, i, p, t):
        return (
            model.bess_discharge_p[i, p, t]
            <= (1 - model.bess_charge[i, p, t]) * model.bess_p_discharge_bounds[i, p][1]
        )

    model.cons_bess_p_discharge_binary = pyo.Constraint(
        model.bess, model.time, rule=bess_p_discharge_binary_rule,
        doc="""
        The real power discharging limit constraint at bess i, phase p, time t in per unit.
        """
    )

    # def bess_q_discharge_binary_rule(model, i, p, t):
    #     return (
    #         model.bess_discharge_q[i, p, t]
    #         <= (1 - model.bess_charge[i, p, t]) * model.bess_q_discharge_bounds[i, p][1]
    #     )

    # model.cons_bess_q_discharge_binary = pyo.Constraint(
    #     model.bess, model.time, rule=bess_q_discharge_binary_rule
    # )
    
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

    # Objective: minimize cost, line loss and voltage deviation
    def obj_rule(model):
        energy_cost = sum(
            model.slack_p[i, p, t] * model.grid_unit_price[t] / 1e6 * s_base
            for i, p in model.slack
            for t in model.time
        )
                
        # line_loss = 0
        # _lines = {(line_key[0], line_key[1]): line_value for line_key, line_value in lines.items()}
        # for line_key, line_value in _lines.items():
        #     for t in model.time:
        #         phases = line_value['phases']
        #         if 'a' in phases:
        #             line_loss += line_value['raa'] * model.p_line_flow[line_key[0], line_key[1], 'a', t] ** 2
        #         if 'b' in phases:
        #             line_loss += line_value['rbb'] * model.p_line_flow[line_key[0], line_key[1], 'b', t] ** 2
        #         if 'c' in phases:
        #             line_loss += line_value['rcc'] * model.p_line_flow[line_key[0], line_key[1], 'c', t] ** 2
        #         if 'a' in phases and 'b' in phases and not np.isnan(line_value['rab']):
        #             line_loss += 2 * line_value['rab'] * model.p_line_flow[line_key[0], line_key[1], 'a', t] * model.p_line_flow[line_key[0], line_key[1], 'b', t]
        #         if 'a' in phases and 'c' in phases and not np.isnan(line_value['rac']):
        #             line_loss += 2 * line_value['rac'] * model.p_line_flow[line_key[0], line_key[1], 'a', t] * model.p_line_flow[line_key[0], line_key[1], 'c', t]
        #         if 'b' in phases and 'c' in phases and not np.isnan(line_value['rbc']):
        #             line_loss += 2 * line_value['rbc'] * model.p_line_flow[line_key[0], line_key[1], 'b', t] * model.p_line_flow[line_key[0], line_key[1], 'c', t]
                        
        voltage_deviation = sum(
            (model.v_mag[i, p, t] - 1) ** 2
            for i, p in model.bus
            for t in model.time
        )
        line_loss = 0
        return energy_cost + line_loss + voltage_deviation

    model.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize,
        doc="""
        The objective function to minimize.
        
        In this model, the objective function includes the cost of energy reflected by the slack bus, line loss and voltage deviation (deviation from 1 per unit).
        """
    )

    return model