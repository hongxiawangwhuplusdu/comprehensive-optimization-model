import os.path
import pathlib
import sys

sys.path.append(str(pathlib.Path(__file__).parent.parent.resolve()))
sys.path.append(r"F:\LinDistFlow\vm_demo")
sys.path.append(r"F:\LinDistFlow\lindistflow")
sys.path.append(r"F:\LinDistFlow")
import pandas as pd
import numpy as np
import random
import logging
import pyomo.environ as pyo
from pyomo.opt import SolverStatus, TerminationCondition
from lindistflow.lindistflow_model import lindistflow_3_phase_model
from lindistflow.parse import parse_data
# from event_bus import EventBus
from simulation_config_for_du import *
from datetime import datetime

logger = logging.getLogger('pyomo')
logging.basicConfig(level=logging.INFO)

handler = logging.FileHandler('derms_demo_control_center_log.log')
handler.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

logger.addHandler(handler)


def load_cyme_model(cyme_study_path):
    from ezcyme import EzCyme
    from ezcyme.io.parse_device import to_dfs
    cyme_study = EzCyme(os.path.abspath(cyme_study_path))
    bus, branch, regulator, capacitor, pv, bess = to_dfs(cyme_study)
    return bus, branch, regulator, capacitor, pv, bess


def build_opf_model(if_opt_Q=False, if_opt_reg_tap=False, if_opt_switch_state=False, if_opt_cap_state=False, if_opt_QV_curve=False, time=[i for i in range(24)], time_dict_base2reg={0: 0}, time_dict_base2switch={0: 0}, time_dict_base2cap={0: 0}, time_dict_base2QV={0: 0}, obj_weights={}, extra_load_scaling_factor=1):
    case_folder = "cyme_model_ieee123_export"
    folder = f"C:/Users/hongxiawang/OneDrive - University of Denver/DU/Eaton/DER2025/derms_demo_final/cases/csv/{case_folder}"

    # bus_data = pd.read_csv(f"{folder}/bus_data.csv")
    # branch_data = pd.read_csv(f"{folder}/branch_data.csv")
    # cap_data = pd.read_csv(f"{folder}/cap_data.csv")
    # gen_data = pd.read_csv(f"{folder}/gen_data.csv")
    # reg_data = pd.read_csv(f"{folder}/reg_data.csv")
    # bess_data = pd.read_csv(f"{folder}/bess_data.csv")
    load_profiles = pd.read_csv(f"{folder}/load_profiles.csv")
    pv_profiles = pd.read_csv(f"{folder}/pv_profiles.csv")

    bus_data, branch_data, reg_data, cap_data, gen_data, bess_data = load_cyme_model(
        r'IEEE_123_node_test_feeder_ori_copy_open_2_per_phase.sxst')

    grid_unit_price_profiles = {0: 24, 1: 21, 2: 17, 3: 16, 4: 22, 5: 33, 6: 45, 7: 50, 8: 46, 9: 45, 10: 40, 11: 40,
                                12: 40, 13: 43, 14: 44, 15: 47, 16: 52, 17: 59, 18: 61, 19: 77, 20: 50, 21: 47, 22: 38,
                                23: 31}



    bus_data[["v_min", "v_max"]] = (0.95, 1.05)
    # bus_data[["v_min", "v_max"]] = (0.9, 1.1)

    bus_data.loc[bus_data["bus_type"] == "SWING", ["v_min", "v_max"]] = (1, 1)
    # gen_data[['sa_max', 'sb_max', 'sc_max']] = gen_data[['sa_max', 'sb_max', 'sc_max']] * 10

    (
        slack_bus,
        load_buses,
        gen_buses,
        cap_buses,
        lines,
        transformers,
        switches,
        regulators,
        bess_buses,
        load_profiles,
        gen_profiles
    ) = parse_data(bus_data, branch_data, cap_data, gen_data, reg_data, bess_data, load_profiles, pv_profiles)
  



    load_profiles_df = pd.read_csv(f"{folder}/scaled_load_profiles_1.05.csv")
    load_profiles = {}
    for _, row in load_profiles_df.iterrows():
        bus_id = str(row['bus_id'])
        phase = str(row['phase'])
        hour = int(row['hour'])
        p = row['p_kw'] / 1000 * extra_load_scaling_factor  # Convert back from kW to MW
        q = row['q_kvar'] / 1000 * extra_load_scaling_factor  # Convert back from kVar to MVar

        if bus_id not in load_profiles:
            load_profiles[bus_id] = {}
        if phase not in load_profiles[bus_id]:
            load_profiles[bus_id][phase] = {}
        if hour not in load_profiles[bus_id][phase]:
            load_profiles[bus_id][phase][hour] = {}

        load_profiles[bus_id][phase][hour] = {
            f'pl_{phase}': p,
            f'ql_{phase}': q
        }

    extra_gen_profiles = None
    model = lindistflow_3_phase_model(
        slack_bus,
        load_buses,
        lines,
        gen_buses=gen_buses,
        transformers=transformers,
        switches=switches,
        regulators=regulators,
        cap_buses=cap_buses,
        bess_buses=bess_buses,
        time=time,
        time_dict_base2reg=time_dict_base2reg,
        time_dict_base2switch=time_dict_base2switch,
        time_dict_base2cap=time_dict_base2cap,
        time_dict_base2QV=time_dict_base2QV,
        grid_unit_price_profiles=grid_unit_price_profiles,
        load_profiles=load_profiles,
        gen_profiles=gen_profiles,
        extra_gen_profiles=extra_gen_profiles,
        plot_network=False,
        if_opt_Q=if_opt_Q,
        if_opt_reg_tap=if_opt_reg_tap,
        if_opt_switch_state=if_opt_switch_state,
        if_opt_cap_state=if_opt_cap_state,
        if_opt_QV_curve=if_opt_QV_curve,
        obj_weights=obj_weights
    )
    return model


INITIAL_STRATEGIES = ["rNLP", "max_binary", "initial_binary", 'FP']


def solve_opf_model_mindtpy(model, max_retry=len(INITIAL_STRATEGIES)):
    solver = pyo.SolverFactory("mindtpy")  # mixed integer non-linear
    solver._version_timeout = 5  # however many seconds you choose
    retry = 0
    while retry < max_retry:
        init_strategy = INITIAL_STRATEGIES[retry]
        logger.info(f"using init_strategy as {init_strategy}")
        try:
            results = solver.solve(model, init_strategy=init_strategy,
                                    strategy='OA',#['OA', 'ECP', 'GOA']
                                    mip_solver="glpk",# gurobi cbc glpk appsi_highs
                                    nlp_solver="ipopt", 
                                    constraint_tolerance=1e-4, #1e-5
                                    integer_tolerance=1e-3,#1e-5
                                    small_dual_tolerance=1e-5,#1e-8
                                    use_mcpp = True,
                                    time_limit=600,
                                    tee=True)
            break 
        except Exception as e:
            retry += 1
            logger.warning(f"mindtpy runtime error: {e}, retry: ")
    else:
        results = "runtime error"
    return results

def solve_opf_model_mindtpy_defined(model, init_strategy, mip_solver):
    solver = pyo.SolverFactory("mindtpy")  # mixed integer non-linear
    solver._version_timeout = 5  # however many seconds you choose
    results = solver.solve(model, init_strategy=init_strategy,
                                    strategy='OA',
                                    mip_solver=mip_solver,#"glpk",# gurobi cbc glpk
                                    nlp_solver="cbc", 
                                    constraint_tolerance=1e-4, #1e-5
                                    integer_tolerance=1e-3,#1e-5
                                    small_dual_tolerance=1e-5,#1e-8
                                    time_limit=3600,
                                    tee=True)
    return results
    # model.load(results)
    # if (results.solver.status == SolverStatus.ok) and (results.solver.termination_condition == TerminationCondition.optimal):
    #     return 1
    # elif (results.solver.termination_condition == TerminationCondition.infeasible):
    #     print("Model is infeasible")
    #     return -1
    # else:
    #     print("Solver Status: ", results.solver.status)
    #     return 0


def solve_opf_model_glpk(model, max_retry=3):
    solver = pyo.SolverFactory("glpk")
    solver._version_timeout = 5
    retry = 1
    while retry < max_retry:
        try:
            results = solver.solve(model, tee=True)
            break
        except Exception as e:
            retry += 1
            logger.warning(f"glpk runtime error: {e}, retry: ")
    else:
        results = "runtime error"
    return results


def gen_p_bounds_rule(model, i, p, t):
    return (pyo.value(model.gen_p_bounds[i, p, t])[0], model.gen_p[i, p, t], pyo.value(model.gen_p_bounds[i, p, t])[1])


def gen_q_bounds_rule(model, i, p, t):
    return (pyo.value(model.gen_q_bounds[i, p, t])[0], model.gen_q[i, p, t], pyo.value(model.gen_q_bounds[i, p, t])[1])


def der_limit_rule(model, i, p, t):
    return (
        0,
        model.gen_p[i, p, t] ** 2 + model.gen_q[i, p, t] ** 2,
        pyo.value(model.gen_s_bounds[i, p, t])[1] ** 2,
    )


def move_to_next_hour(model, if_opt_Q=False):
    model = rolling_time_based_parameters(model, model.grid_unit_price)
    model = rolling_time_based_parameters_with_bus(model, model.load_p)
    model = rolling_time_based_parameters_with_bus(model, model.load_q)
    model = rolling_time_based_parameters_with_bus(model, model.gen_p_bounds)
    model = rolling_time_based_parameters_with_bus(model, model.gen_q_bounds)
    model = rolling_time_based_parameters_with_bus(model, model.gen_s_bounds)

    if model.find_component('cons_gen_p_bounds'):
        model.del_component(model.cons_gen_p_bounds)
        model.cons_gen_p_bounds = pyo.Constraint(model.gen, model.time, rule=gen_p_bounds_rule,
                                                 doc="""
                                                The real power generation bounds for optimization at generator i, phase p, time t in per unit.
                                                """)
    if if_opt_Q:
        if model.find_component('cons_gen_q_bounds'):
            model.del_component(model.cons_gen_q_bounds)
            model.cons_gen_q_bounds = pyo.Constraint(model.gen, model.time, rule=gen_q_bounds_rule,
                                                     doc="""
                                                    The reactive power generation bounds for optimization at generator i, phase p, time t in per unit.
                                                    """)
        if model.find_component('cons_der_limit'):
            model.del_component(model.cons_der_limit)
            model.cons_der_limit = pyo.Constraint(
                model.gen, model.time, rule=der_limit_rule,
                doc="""
                The output limit constraint at generator i, phase p, time t in per unit.
                """
            )
    return model


def rolling_time_based_parameters(model, model_param):
    for t in model_param:
        if t == model.time.first():
            first_time_value = pyo.value(model_param[t])
            model_param[t] = model_param[t + 1]
        else:
            if t + 1 in model.time:
                model_param[t] = model_param[t + 1]
            else:
                model_param[t] = first_time_value
    return model


def rolling_time_based_parameters_with_bus(model, model_param):
    for i, p, t in model_param:
        if t == model.time.first():
            first_time_value = pyo.value(model_param[i, p, t])
            model_param[i, p, t] = model_param[i, p, t + 1]
        else:
            if t + 1 in model.time:
                model_param[i, p, t] = model_param[i, p, t + 1]
            else:
                model_param[i, p, t] = first_time_value
    return model


PV_NODE_DEVICE_ID_MAPPINGS = {
    '251': {
        PH_A_LABEL: 'PV_251A',
        PH_B_LABEL: 'PV_251B',
        PH_C_LABEL: 'PV_251C'
    },
    '66': {
        PH_A_LABEL: 'PV_66A',
        PH_B_LABEL: 'PV_66B',
        PH_C_LABEL: 'PV_66C'
    },
    '450-451': {
        PH_A_LABEL: 'PV_450-451A',
        PH_B_LABEL: 'PV_450-451B',
        PH_C_LABEL: 'PV_450-451C'
    }
}

PV_DEVICE_ID_NODE_MAPPINGS = {
    'PV_251A': ('251', 'a'),
    'PV_251B': ('251', 'b'),
    'PV_251C': ('251', 'c'),
    'PV_66A': ('66', 'a'),
    'PV_66B': ('66', 'b'),
    'PV_66C': ('66', 'c'),
    'PV_450-451A': ('450-451', 'a'),
    'PV_450-451B': ('450-451', 'b'),
    'PV_450-451C': ('450-451', 'c'),
}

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


def get_opf_decision_variable_values(model, specific_time):
    """
    Get OPF decision variables values from pyomo model
    and prepare pv_setpoints directly indexed by PV IDs.

    Parameters:
    - bus: Event bus instance for communication.
    - model: Pyomo model containing optimization results.
    - specific_time: The time step at which to extract data.
    """
    pv_setpoints = {DATA_ID: {}}
    bess_setpoints = {DATA_ID: {}}
    bess_socs = {DATA_ID: {}}
    for i, p in model.gen:
        pv_dispatch_value_active_power = pyo.value(model.gen_p[i, p, specific_time]) * 1000
        pv_dispatch_value_reactive_power = pyo.value(model.gen_q[i, p, specific_time]) * 1000

        pv_device_id_phase_a = PV_NODE_DEVICE_ID_MAPPINGS[i][PH_A_LABEL]
        pv_device_id_phase_b = PV_NODE_DEVICE_ID_MAPPINGS[i][PH_B_LABEL]
        pv_device_id_phase_c = PV_NODE_DEVICE_ID_MAPPINGS[i][PH_C_LABEL]

        if p == 'a':
            pv_device_id = pv_device_id_phase_a
        elif p == 'b':
            pv_device_id = pv_device_id_phase_b
        else:
            pv_device_id = pv_device_id_phase_c

        if pv_device_id not in pv_setpoints[DATA_ID]:
            pv_setpoints[DATA_ID][pv_device_id] = {
                ACTIVE_POWER_LABEL: pv_dispatch_value_active_power,
                # ACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: pv_dispatch_value_active_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # },
                # REACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: pv_dispatch_value_reactive_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # }
                REACTIVE_POWER_LABEL: pv_dispatch_value_reactive_power
            }

    for i, p in model.bess:
        bess_dispatch_value_charge_active_power = pyo.value(model.bess_charge_p[i, p, specific_time])
        bess_dispatch_value_discharge_active_power = pyo.value(model.bess_discharge_p[i, p, specific_time])
        bess_dispatch_value_charge_reactive_power = pyo.value(model.bess_charge_q[i, p, specific_time])
        bess_dispatch_value_discharge_reactive_power = pyo.value(model.bess_discharge_q[i, p, specific_time])

        bess_device_id_phase_a = BESS_NODE_DEVICE_ID_MAPPINGS[i][PH_A_LABEL]
        bess_device_id_phase_b = BESS_NODE_DEVICE_ID_MAPPINGS[i][PH_B_LABEL]
        bess_device_id_phase_c = BESS_NODE_DEVICE_ID_MAPPINGS[i][PH_C_LABEL]

        if p == 'a':
            bess_device_id = bess_device_id_phase_a
        elif p == 'b':
            bess_device_id = bess_device_id_phase_b
        else:
            bess_device_id = bess_device_id_phase_c

        if_charge_p = pyo.value(model.bess_charge_decision_p[i, p, specific_time])
        if if_charge_p == 1:
            bess_dispatch_active_power = bess_dispatch_value_charge_active_power * 1000
        else:
            bess_dispatch_active_power = bess_dispatch_value_discharge_active_power * 1000 * -1
        if_charge_q = pyo.value(model.bess_charge_decision_q[i, p, specific_time])
        if if_charge_q == 1:
            bess_dispatch_reactive_power = bess_dispatch_value_charge_reactive_power * 1000
        else:
            bess_dispatch_reactive_power = bess_dispatch_value_discharge_reactive_power * 1000 * -1

        # bess_dispatch_reactive_power = 0

        if bess_device_id not in bess_setpoints[DATA_ID]:
            bess_setpoints[DATA_ID][bess_device_id] = {
                # ACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: bess_dispatch_active_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # },
                # REACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: bess_dispatch_reactive_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # }
                ACTIVE_POWER_LABEL: bess_dispatch_active_power * -1, # times -1 to obey the convention of CYME for bess charge and discharge
                REACTIVE_POWER_LABEL: bess_dispatch_reactive_power * -1  # times -1 to obey the convention of CYME for bess charge and discharge
            }

            bess_socs[DATA_ID][bess_device_id] = pyo.value(model.bess_soc[i, p, specific_time + 1])

    return pv_setpoints, bess_setpoints, bess_socs


def get_objective_value(model):
    """
    Get OPF objective values from pyomo model.

    Parameters:
    - model: Pyomo model containing optimization results.
    """
    energy_cost = pyo.value(model.exp_energy_cost)
    power_loss = pyo.value(model.exp_power_loss)
    voltage_deviation = pyo.value(model.exp_voltage_deviation)
    # total = pyo.value(model.obj)
    obj_values = {
        "energy_cost": energy_cost,
        "power_loss": power_loss,
        "voltage_deviation": voltage_deviation,
        "total": energy_cost + power_loss + voltage_deviation
    }
    return obj_values


def convert_to_linear_model(model):
    """
    Remove all nonlinear constraints and set objective function to constant, thus make the model only power flow model with some bound constraint
    """
    if model.find_component('cons_gen_p_bounds'):
        model.del_component(model.cons_gen_p_bounds)
    if model.find_component('cons_gen_q_bounds'):
        model.del_component(model.cons_gen_q_bounds)
    if model.find_component('cons_bess_p_charge_bounds'):
        model.del_component(model.cons_bess_p_charge_bounds)
    if model.find_component('cons_bess_p_discharge_bounds'):
        model.del_component(model.cons_bess_p_discharge_bounds)
    if model.find_component('cons_bess_q_charge_bounds'):
        model.del_component(model.cons_bess_q_charge_bounds)
    if model.find_component('cons_bess_q_discharge_bounds'):
        model.del_component(model.cons_bess_q_discharge_bounds)
    # because using peak shaving strategy, we should remove this bound constraint, otherwise it is very likely infeasible due to soc out of range (may come from numerical errors)
    if model.find_component('cons_bess_soc_bounds'):
        model.del_component(model.cons_bess_soc_bounds)

    if model.find_component('cons_der_limit'):
        model.del_component(model.cons_der_limit)
    if model.find_component('cons_bess_charge_limit'):
        model.del_component(model.cons_bess_charge_limit)
    if model.find_component('cons_bess_discharge_limit'):
        model.del_component(model.cons_bess_discharge_limit)
    if model.find_component('cons_bess_limit'):
        model.del_component(model.cons_bess_limit)
    if model.find_component('cons_bess_p_charge_binary'):
        model.del_component(model.cons_bess_p_charge_binary)
    if model.find_component('cons_bess_q_charge_binary'):
        model.del_component(model.cons_bess_q_charge_binary)
    if model.find_component('cons_bess_p_discharge_binary'):
        model.del_component(model.cons_bess_p_discharge_binary)
    if model.find_component('cons_bess_q_discharge_binary'):
        model.del_component(model.cons_bess_q_discharge_binary)
    if model.find_component('cons_bess_soc_init'):
        model.del_component(model.cons_bess_soc_init)
    if model.find_component('cons_bess_soc'):
        model.del_component(model.cons_bess_soc)

    # if model.find_component('cons_bus_v_squared_bounds'):
    #     model.del_component(model.cons_bus_v_squared_bounds)

    # if model.find_component('exp_energy_cost'):
    #     model.del_component(model.exp_energy_cost)
    # if model.find_component('exp_power_loss'):
    #     model.del_component(model.exp_power_loss)
    # if model.find_component('exp_voltage_deviation'):
    #     model.del_component(model.exp_voltage_deviation)
    model.obj = 0

    return model


def set_decision_variables(model, peak_shaving_df):
    """
    Set decision variables for peak shaving strategy, but still using pyomo to solve the power flow.

    Parameters:
    - model: Pyomo model containing profiles data.
    - peak_shaving_df: peak shaving strategy for bess
    """
    # set pv real to maximum, no reactive power
    for i, p in model.gen:
        for t in model.time:
            model.gen_p[i, p, t].fix(max(pyo.value(model.gen_p_bounds[i, p, t])[1], 0))
            model.gen_q[i, p, t].fix(0)
    # set bess real from peak shaving strategy, no reactive power
    for i, p in model.bess:
        for t in model.time:
            bess_dispatch_active_power = \
            peak_shaving_df[(peak_shaving_df['node_id'] == i) & ((peak_shaving_df['hour']) % 24 == t)][
                'bess_output'].iloc[0] / 3
            bess_dispatch_active_power = bess_dispatch_active_power / 1000  # from kw to mw
            if bess_dispatch_active_power >= 0:
                model.bess_charge_decision_p[i, p, t].fix(1)
                model.bess_charge_p[i, p, t].fix(max(bess_dispatch_active_power, 0))
                model.bess_discharge_p[i, p, t].fix(0)
            else:
                model.bess_charge_decision_p[i, p, t].fix(0)
                model.bess_charge_p[i, p, t].fix(0)
                model.bess_discharge_p[i, p, t].fix(max(-bess_dispatch_active_power, 0))

            model.bess_charge_decision_q[i, p, t].fix(0)
            model.bess_charge_q[i, p, t].fix(0)
            model.bess_discharge_q[i, p, t].fix(0)
    return model


def calculate_objective_value(model, s_base=1e6):
    # energy cost
    for t in model.time:
        total_load_p = sum(pyo.value(model.load_p[i, p, t]) for i, p in model.bus)
        total_pv_p = sum(pyo.value(model.gen_p[i, p, t]) for i, p in model.gen)
        # total_bess
        # net_load =
    energy_cost = sum(
        model.gen_p[i, p, t] * model.grid_unit_price[t] / 1e6 * s_base
        for i, p in model.bus
        for t in model.time
    )


# class ControlCenter:
#     def __init__(self, grid_vm_ip, control_center_ip='10.130.180.229', grid_vm_id=GRID_VM_ID,
#                  control_center_vm_id=CONTROL_CENTER_VM_ID):
#         self.publish_bus = EventBus(host=control_center_ip, vm_id=control_center_vm_id)
#         self.subscribe_bus = EventBus(host=grid_vm_ip, vm_id=grid_vm_id)
#         self.soc_queue_name = self.subscribe_bus.declare_queue(BESS_SOCS_ID)
#         self.model = None
#         self.current_hour = 0
#         self.latest_soc = None
#         self.latest_self_bess_socs = None
#         self.peak_shaving_df = pd.DataFrame()

#     def build_opf_model(self, if_opt_Q=False, obj_weights={}, extra_load_scaling_factor=1):
#         self.model = build_opf_model(if_opt_Q, obj_weights, extra_load_scaling_factor)

#     def fetch_latest_soc(self):
#         latest_message = None

#         while True:
#             method_frame, properties, body = self.subscribe_bus.channel.basic_get(queue=self.soc_queue_name,
#                                                                                   auto_ack=True)
#             if body:
#                 tmp = eval(body)
#                 logger.info(f"{datetime.now()}: {tmp}")
#                 latest_message = body
#             else:
#                 break

#         if latest_message:
#             message = eval(latest_message)
#             logger.info("Fetched latest SOC data from the queue.")
#             logger.info(f"Latest soc from grid vm: {message}")
#             logger.info(f"Latest soc calculated by control center: {self.latest_self_bess_socs}")
#             self.latest_soc = message.get(DATA_ID, {})
#         else:
#             logger.warning("No SOC data available in the queue.")
#             if self.current_hour == 0:
#                 logger.warning("First hour, using 0.5 as SOC for all bess.")
#                 self.latest_soc = {bess_device_id: 0.5 for bess_device_id in BESS_DEVICE_ID_NODE_MAPPINGS.keys()}
#             else:
#                 logger.warning("Not first hour, using SOC from last time opf for all bess.")
#                 self.latest_soc = self.latest_self_bess_socs.get(DATA_ID, {})

#     def run_optimization(self, if_opt_Q=False):
#         logger.info(f"Current hour: {self.current_hour}")
#         if self.model is None:
#             self.build_opf_model(if_opt_Q)

#         if self.latest_soc:
#             logger.info("Using latest SOC data for optimization.")
#             for bess_device_id, soc_value in self.latest_soc.items():
#                 bess_node_id, bess_phase = BESS_DEVICE_ID_NODE_MAPPINGS[bess_device_id]
#                 self.model.bess_soc_init[bess_node_id, bess_phase] = soc_value
#             logger.info("OPF model initial SOC updated.")
#         else:
#             logger.warning("No SOC data available. Optimization may use stale or default values.")

#         results = solve_opf_model_mindtpy(self.model)
#         if not isinstance(results, str):
#             if (results.solver.status == SolverStatus.ok) and (
#                     results.solver.termination_condition == TerminationCondition.optimal):
#                 pv_setpoints, bess_setpoints, bess_socs = get_opf_decision_variable_values(self.model,
#                                                                                            0)  # also use the first hour for dispatch
#                 self.latest_self_bess_socs = bess_socs
#                 obj_value = get_objective_value(self.model)
#                 logger.info(pv_setpoints)
#                 logger.info(bess_setpoints)
#                 logger.info(obj_value)
#                 self.publish_setpoints(pv_setpoints, bess_setpoints, bess_socs, obj_value)
#             elif results.solver.termination_condition == TerminationCondition.infeasible:
#                 logger.warning("Problem is infeasible, not dispatching")
#             else:
#                 logger.warning(f"Solver Status: {results.solver.status}, not dispatching")
#         else:
#             logger.warning(results)

#         self.model = move_to_next_hour(self.model, if_opt_Q)
#         self.current_hour += 1

#     def publish_setpoints(self, pv_setpoints, bess_setpoints, bess_socs, obj_value=None):
#         self.publish_bus.publish_event(PV_SETPOINTS_ID, pv_setpoints)
#         logger.info("PV dispatch setpoints published.")
#         self.publish_bus.publish_event(BESS_SETPOINTS_ID, bess_setpoints)
#         logger.info("BESS dispatch setpoints published.")

#         if obj_value:
#             msg = {HOUR_ENDING: self.current_hour, "obj": obj_value}
#             # print(obj_value)    #{'energy_cost': 3098.344564191012, 'power_loss': 1.3568604414188188, 'voltage_deviation': 25.350618119219696, 'total': 3125.052042751651}
#         else:
#             msg = {HOUR_ENDING: self.current_hour, "obj": {}}
#         self.publish_bus.publish_event(READY_TO_DISPATCH_ID, msg)
#         logger.info("Ready to dispatch signal published.")

#     def periodic_optimization(self, if_opt_Q=False):
#         logger.info("Running periodic optimization strategy.")
#         self.fetch_latest_soc()
#         self.run_optimization(if_opt_Q)

#     def periodic_peak_shaving(self,
#                               peak_shaving_strategy_path=r'cases/csv/cyme_model_ieee123_export/bess_output_increased_load_with_regulator_with_der_100_percent_linear_manual_peak_shaving_with_scaling.csv'):
#         logger.info("Running peak shaving strategy.")
#         if self.peak_shaving_df.empty:
#             self.peak_shaving_df = pd.read_csv(peak_shaving_strategy_path)
#         logger.info(f"Current hour: {self.current_hour}")

#         ## still use pyomo opf model to solve the problem (for solving power flow), but fix the decisition variables to the peak shaving strategy
#         self.model = set_decision_variables(self.model, self.peak_shaving_df)
#         self.model = convert_to_linear_model(self.model)
#         results = solve_opf_model_glpk(self.model)
#         if not isinstance(results, str):
#             if (results.solver.status == SolverStatus.ok) and (
#                     results.solver.termination_condition == TerminationCondition.optimal):
#                 pv_setpoints, bess_setpoints, bess_socs = get_peak_shaving_decision_variable_values(
#                     self.peak_shaving_df, 0, self.model)
#                 self.latest_self_bess_socs = bess_socs
#                 obj_value = get_objective_value(self.model)
#                 logger.info(pv_setpoints)
#                 logger.info(bess_setpoints)
#                 logger.info(obj_value)
#                 self.publish_setpoints(pv_setpoints, bess_setpoints, bess_socs, obj_value)
#             elif results.solver.termination_condition == TerminationCondition.infeasible:
#                 logger.warning("Problem is infeasible, still dispatching under peak shaving strategy")
#             else:
#                 logger.warning(f"Solver Status: {results.solver.status}, still dispatching under peak shaving strategy")
#         else:
#             logger.warning(results)

#         self.model = move_to_next_hour(self.model)
#         self.peak_shaving_df['hour'] -= 1
#         self.peak_shaving_df['hour'] += 24
#         self.peak_shaving_df['hour'] %= 24
#         self.current_hour += 1


def get_peak_shaving_decision_variable_values(df, specific_time, model):
    """
    Get Peak Shaving decision variables values

    Parameters:
    - df: Peak Shaving strategy dataframe.
    - specific_time: The time step at which to extract data.
    """
    current_hour_df = df[df['hour'] == specific_time]
    next_hour_df = df[df['hour'] == specific_time + 1]

    pv_setpoints = {DATA_ID: {}}
    bess_setpoints = {DATA_ID: {}}
    bess_socs = {DATA_ID: {}}
    for i, p in model.gen:
        pv_dispatch_value_active_power = pyo.value(model.gen_p_bounds[i, p, specific_time])[
                                             1] * 1000  # dispatch PV maximum real power
        pv_dispatch_value_reactive_power = 0  # dispatch no reactive power

        pv_device_id_phase_a = PV_NODE_DEVICE_ID_MAPPINGS[i][PH_A_LABEL]
        pv_device_id_phase_b = PV_NODE_DEVICE_ID_MAPPINGS[i][PH_B_LABEL]
        pv_device_id_phase_c = PV_NODE_DEVICE_ID_MAPPINGS[i][PH_C_LABEL]

        if p == 'a':
            pv_device_id = pv_device_id_phase_a
        elif p == 'b':
            pv_device_id = pv_device_id_phase_b
        else:
            pv_device_id = pv_device_id_phase_c

        if pv_device_id not in pv_setpoints[DATA_ID]:
            pv_setpoints[DATA_ID][pv_device_id] = {
                ACTIVE_POWER_LABEL: float(pv_dispatch_value_active_power),
                # ACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: pv_dispatch_value_active_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # },
                # REACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: pv_dispatch_value_reactive_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # }
                REACTIVE_POWER_LABEL: float(pv_dispatch_value_reactive_power)
            }

    for i, p in model.bess:
        bess_dispatch_active_power = current_hour_df[current_hour_df['node_id'] == i]['bess_output'].iloc[0] / 3

        bess_device_id_phase_a = BESS_NODE_DEVICE_ID_MAPPINGS[i][PH_A_LABEL]
        bess_device_id_phase_b = BESS_NODE_DEVICE_ID_MAPPINGS[i][PH_B_LABEL]
        bess_device_id_phase_c = BESS_NODE_DEVICE_ID_MAPPINGS[i][PH_C_LABEL]

        if p == 'a':
            bess_device_id = bess_device_id_phase_a
        elif p == 'b':
            bess_device_id = bess_device_id_phase_b
        else:
            bess_device_id = bess_device_id_phase_c

        bess_dispatch_reactive_power = 0

        if bess_device_id not in bess_setpoints[DATA_ID]:
            bess_setpoints[DATA_ID][bess_device_id] = {
                # ACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: bess_dispatch_active_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # },
                # REACTIVE_POWER_LABEL: {
                #     PH_A_LABEL: bess_dispatch_reactive_power,
                #     PH_B_LABEL: 0,
                #     PH_C_LABEL: 0
                # }
                ACTIVE_POWER_LABEL: float(bess_dispatch_active_power) * -1, # times -1 to obey the convention of CYME for bess charge and discharge
                REACTIVE_POWER_LABEL: float(bess_dispatch_reactive_power) * -1  # times -1 to obey the convention of CYME for bess charge and discharge
            }

            bess_socs[DATA_ID][bess_device_id] = next_hour_df[next_hour_df['node_id'] == i]['soc'].iloc[0]

    return pv_setpoints, bess_setpoints, bess_socs

def run_multi_stage_optimization(total_hours=24, stage_hours=4, obj_weights={'energy_cost': 1, 'voltage_violation': 1}):
    """
    Run multi-stage optimization with regulator optimization first, then QV curve optimization
    for each 6-hour block.
    
    Args:
        total_hours (int): Total simulation hours (default 24)
        stage_hours (int): Hours per stage (default 6)
    
    Returns:
        dict: Results for each stage including regulator positions, QV curves, and losses
    """
    num_stages = total_hours // stage_hours
    results_by_stage = {}
    
    for stage in range(num_stages):
        print(f"\nStarting optimization for hours {stage*stage_hours}-{(stage+1)*stage_hours-1}")
        
        # Calculate time periods for this stage
        time = [i + (stage * stage_hours) for i in range(stage_hours)]
        
        # Initialize time dictionaries for this stage
        time_dict_base2reg = {t: t // stage_hours for t in time}
        time_dict_base2switch = {t: t // stage_hours for t in time}  
        time_dict_base2cap = {t: t // stage_hours for t in time}
        time_dict_base2QV = {t: t // stage_hours for t in time}
        
        # Stage 1: Optimize regulators only
        print(f"Stage {stage + 1}.1: Optimizing regulators")
        model_reg = build_opf_model(
            if_opt_Q=False,  # No Q optimization in regulator stage
            if_opt_reg_tap=True,  # Enable regulator optimization
            if_opt_switch_state=False,
            if_opt_cap_state=False,
            if_opt_QV_curve=False,  # Disable QV curve optimization
            time=time,
            time_dict_base2reg=time_dict_base2reg,
            time_dict_base2switch=time_dict_base2switch,
            time_dict_base2cap=time_dict_base2cap,
            time_dict_base2QV=time_dict_base2QV,
            obj_weights=obj_weights
        )
        
        # Solve regulator optimization
        reg_results = solve_opf_model_mindtpy_defined(model_reg, 'rNLP', 'glpk')
        
        if not isinstance(reg_results, str) and reg_results.solver.status == SolverStatus.ok:
            # Extract regulator positions
            reg_positions = {}
            for i, j, p, stage in model_reg.regulator_tap:
                reg_positions[(i, j, p, stage)] = pyo.value(model_reg.regulator_tap[i, j, p, stage])
            
            # Stage 2: Fix regulators and optimize QV curve
            print(f"Stage {stage + 1}.2: Optimizing QV curve with fixed regulators")
            model_qv = build_opf_model(
                if_opt_Q=True,  # Enable Q optimization
                if_opt_reg_tap=True,  
                if_opt_switch_state=False,
                if_opt_cap_state=False,
                if_opt_QV_curve=True,  # Enable QV curve optimization
                time=time,
                time_dict_base2reg=time_dict_base2reg,
                time_dict_base2switch=time_dict_base2switch,
                time_dict_base2cap=time_dict_base2cap,
                time_dict_base2QV=time_dict_base2QV,
                obj_weights=obj_weights
            )
            
            # Fix regulator positions from first stage
            for (i, j, p, stage), tap_position in reg_positions.items():
                model_qv.regulator_tap[i, j, p, stage].fix(tap_position)
            print(f"Regulator positions fixed: {reg_positions}", )
            
            # Solve QV optimization
            qv_results = solve_opf_model_mindtpy_defined(model_qv, 'initial_binary', 'glpk')
            # qv_results = solve_opf_model_mindtpy(model_qv)
            
            if not isinstance(qv_results, str) and qv_results.solver.status == SolverStatus.ok:
                # Get results for this stage
                QV_curves = {}
                for i, p in model_qv.gen:
                    V1 = model_qv.gen_qv_V1[i, p, stage].value
                    V2 = model_qv.gen_qv_V2[i, p, stage].value
                    V3 = model_qv.gen_qv_V3[i, p, stage].value
                    V4 = model_qv.gen_qv_V4[i, p, stage].value
                    QV_curves[i, p] = [V1, V2, V3, V4]
                
                pv_p_setpoints = {}
                pv_q_setpoints = {}
                bess_charge_p_setpoints = {}
                bess_charge_q_setpoints = {}
                bess_discharge_p_setpoints = {}
                bess_discharge_q_setpoints = {}
                bess_socs = {}

                for i, p in model_qv.gen:
                    for t in model_qv.time:
                        pv_p_setpoints[i, p, t] = model_qv.gen_p[i, p, t].value
                        pv_q_setpoints[i, p, t] = model_qv.gen_q[i, p, t].value
                
                for i, p in model_qv.bess:
                    for t in model_qv.time:
                        bess_charge_p_setpoints[i, p, t] = model_qv.bess_charge_p[i, p, t].value
                        bess_charge_q_setpoints[i, p, t] = model_qv.bess_charge_q[i, p, t].value
                        bess_discharge_p_setpoints[i, p, t] = model_qv.bess_discharge_p[i, p, t].value
                        bess_discharge_q_setpoints[i, p, t] = model_qv.bess_discharge_q[i, p, t].value
                        bess_socs[i, p, t] = model_qv.bess_soc[i, p, t].value

                obj_value = get_objective_value(model_qv)
                
                # Store results for this stage
                results_by_stage[stage] = {
                    'hours': (stage*stage_hours, (stage+1)*stage_hours-1),
                    'regulator_positions': reg_positions,
                    'pv_p_setpoints': pv_p_setpoints,
                    'pv_q_setpoints': pv_q_setpoints,
                    'bess_charge_p_setpoints': bess_charge_p_setpoints,
                    'bess_charge_q_setpoints': bess_charge_q_setpoints,
                    'bess_discharge_p_setpoints': bess_discharge_p_setpoints,
                    'bess_discharge_q_setpoints': bess_discharge_q_setpoints,
                    'bess_socs': bess_socs,
                    'QV_curves': QV_curves,
                    'objective': obj_value
                }
                
                print(f"Completed optimization for hours {stage*stage_hours}-{(stage+1)*stage_hours-1}")
                print(f"Objective value: {obj_value}")
            else:
                print(f"QV optimization failed for hours {stage*stage_hours}-{(stage+1)*stage_hours-1}")
        else:
            print(f"Regulator optimization failed for hours {stage*stage_hours}-{(stage+1)*stage_hours-1}")
    
    return results_by_stage

# Example usage:
# if __name__ == "__main__":
#     # Run the multi-stage optimization
#     results = run_multi_stage_optimization(total_hours=24, stage_hours=4, obj_weights={'energy_cost': 1, 'voltage_violation': 1})
    
#     # Print summary of results
#     for stage, data in results.items():
#         print(f"\nResults for hours {data['hours'][0]}-{data['hours'][1]}:")
#         print(f"Objective value: {data['objective']}")
#         print("Regulator positions:")
#         for (i, j, p), pos in data['regulator_positions'].items():
#             print(f"  Regulator {i}-{j} phase {p}: {pos}")


if __name__ == "__main__":
    strategy = 'opf'
    # strategy = 'peak_shaving'
    if_opt_Q = True
    
    total_opt_hours = 24
    
    if_opt_reg_tap = True
    if_opt_reg_tap_every_x_hours = 6

    if_opt_switch_state =   False
    if_opt_switch_state_every_x_hours = 3

    if_opt_cap_state =  False
    if_opt_cap_state_every_x_hours = 6

    if_opt_QV_curve = False
    if_opt_QV_curve_every_x_hours = 4

    obj_weights = {
        'energy_cost': 1,
        'voltage_violation': 1
    }

    freq_in_minute = 10
    grid_vm_ip = '10.130.180.228'
    control_center_ip = '10.130.180.229'

    # 
    time = [i for i in range(total_opt_hours)]
    time_dict_base2reg = {t: t // if_opt_reg_tap_every_x_hours for t in time}#range(total_opt_hours)
    time_dict_base2switch = {t: t // if_opt_switch_state_every_x_hours for t in time}
    time_dict_base2cap = {t: t // if_opt_cap_state_every_x_hours for t in time}
    time_dict_base2QV = {t: t // if_opt_QV_curve_every_x_hours for t in time}
    model = build_opf_model(if_opt_Q, if_opt_reg_tap, if_opt_switch_state, if_opt_cap_state, if_opt_QV_curve, time, time_dict_base2reg, time_dict_base2switch, time_dict_base2cap, time_dict_base2QV, obj_weights)

    # skip some switch state optimization
    all_switches = [('61', '610', 1), ('95', '228', 1), ('150', '149', 1), ('250', '251', 1), ('300', '350', 1), ('450', '450-451', 1), ('151', '300', 0), ('13', '152', 1), ('18', '135', 1), ('54', '94', 0), ('60', '160', 1), ('97', '197', 1)]
    skiped_switches = [('61', '610', 1), ('95', '228', 1), ('150', '149', 1), ('250', '251', 1), ('300', '350', 1), ('450', '450-451', 1)]
    # skiped_switches += [('97', '197', 1)]
    can_not_be_opt_switches = [('18', '135', 1), ('97', '197', 1), ('61', '610', 1)]
    can_be_opt_switches = [('151', '300', 0), ('54', '94', 0), ('13', '152', 1) ]
    candidate_switches = [switch for switch in all_switches if switch not in skiped_switches + can_not_be_opt_switches + can_be_opt_switches]
    
    #fix the regulators tap position
    # all_regulators = [('150', '149', 'a', 0, 7.0), 
    #                   ('150', '149', 'b', 0, 7.0),  
    #                   ('150', '149', 'c', 0, 7.0), 
    #                   ('160', '67', 'a', 0, 0.0), 
    #                   ('160', '67', 'b', 0, 0.0),  
    #                   ('160', '67', 'c', 0, 0.0), 
    #                   ('25', '26', 'a', 0, 0.0),
    #                   ('25', '26', 'c', 0, -1.0),
    #                   ('9', '14', 'a', 0, -1.0)]

    # all_regulators = [('150', '149', 'a', 0, 3.0), 
    #                   ('150', '149', 'b', 0, 1.0),  
    #                   ('150', '149', 'c', 0, 2.0), 
    #                   ('160', '67', 'a', 0, 1.0), 
    #                   ('160', '67', 'b', 0, 1.0),  
    #                   ('160', '67', 'c', 0, 1.0), 
    #                   ('25', '26', 'a', 0, -1.0),
    #                   ('25', '26', 'c', 0, 0.0),
    #                   ('9', '14', 'a', 0, -1.0)]
    
    # for regulator in all_regulators:
    #     i, j, p, t, s = regulator
    #     model.regulator_tap[i, j, p, :].fix(s)

    # OPTIMIZE SWITCH STATE, FIX THE SWITCH STATE CONNECTED TO LOAD/FEEDER
    # for switch in all_switches:
    #     if switch in skiped_switches:
    #         i, j, s = switch
    #         model.switch_state[i, j, :, :].fix(s)
    
    # fixed_qv_V1 = [(251, 'a', 0, 0.95), (251, 'b', 0, 0.95), (251, 'c', 0, 0.95)]
    # fixed_qv_V2 = [(251, 'a', 0, 0.98), (251, 'b', 0, 0.98), (251, 'c', 0, 0.98)]
    # fixed_qv_V3 = [(251, 'a', 0, 1.00), (251, 'b', 0, 1.00), (251, 'c', 0, 1.00)]
    # fixed_qv_V4 = [(251, 'a', 0, 1.025), (251, 'b', 0, 1.025), (251, 'c', 0, 1.025)]
    
    # for i, p, t, v in fixed_qv_V1:
    #     model.gen_qv_V1[i, p, :].fix(v)
    # for i, p, t, v in fixed_qv_V2:
    #     model.gen_qv_V2[i, p, :].fix(v)
    # for i, p, t, v in fixed_qv_V3:
    #     model.gen_qv_V3[i, p, :].fix(v)
    # for i, p, t, v in fixed_qv_V4:
    #     model.gen_qv_V4[i, p, :].fix(v)
    # results = solve_opf_model_mindtpy(model)
    # pv_setpoints, bess_setpoints, bess_socs = get_opf_decision_variable_values(model, 0)
    # print(pv_setpoints, bess_setpoints, bess_socs)
    # for i in range(6):
    #     model = move_to_next_hour(model, if_opt_Q)
    results = solve_opf_model_mindtpy(model)

    # pv_setpoints, bess_setpoints, bess_socs = get_opf_decision_variable_values(model, 0)
    # PV_251A[i] = pv_setpoints[DATA_ID]['PV_251A'][ACTIVE_POWER_LABEL]




# %%
