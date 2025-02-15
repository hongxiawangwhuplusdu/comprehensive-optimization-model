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
from event_bus import EventBus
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


def build_opf_model(if_opt_Q=False, obj_weights={}, extra_load_scaling_factor=1):
    case_folder = "cyme_model_ieee123_export"
    folder = f"cases/csv/{case_folder}"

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

    time = [i for i in range(24)]
    grid_unit_price_profiles = {0: 24, 1: 21, 2: 17, 3: 16, 4: 22, 5: 33, 6: 45, 7: 50, 8: 46, 9: 45, 10: 40, 11: 40,
                                12: 40, 13: 43, 14: 44, 15: 47, 16: 52, 17: 59, 18: 61, 19: 77, 20: 50, 21: 47, 22: 38,
                                23: 31}

    # if pv_profiles is not None:
    #     # scale pv and bess by factor
    #     pv_bess_ratio = {'66': 3, '251': 3, '450-451': 3}
    #     scale_factors_pv = {'66': None, '251': None, '450-451': None}
    #     scale_factors_bess = {'66': None, '251': None, '450-451': None}
    #     der_target_p_max = {'66': 0.3173, '251': 0.5791, '450-451': 0.2545}
    #     for der_bus_id in scale_factors_pv.keys():
    #         tmp_df = pv_profiles[pv_profiles['bus_id'] == der_bus_id][['hour', 'p_max']].groupby('hour').mean().copy()
    #         pv_peak_hour = tmp_df.idxmax().iloc[0]
    #         pv_peak_p_max = tmp_df.iloc[tmp_df.idxmax()]['p_max'].iloc[0] / 1000   # kW to MW

    #         tmp_df = bess_data[bess_data['bus_id'] == der_bus_id]['s_max'].copy()
    #         bess_peak_p_max = tmp_df.max()  # pu (MW)

    #         # consider the pv_bess_ratio, which means pv should be 3 times of bess
    #         pv_target_p_max = der_target_p_max[der_bus_id] * pv_bess_ratio[der_bus_id] / (pv_bess_ratio[der_bus_id] + 1)
    #         bess_target_p_max = der_target_p_max[der_bus_id] * 1 / (pv_bess_ratio[der_bus_id] + 1)

    #         scale_factors_pv[der_bus_id] = pv_target_p_max / pv_peak_p_max
    #         scale_factors_bess[der_bus_id] = bess_target_p_max / bess_peak_p_max

    #     # scale pv by factor
    #     cols = ['p_max', 'pa_max', 'pb_max', 'pc_max', 'sa_max', 'sb_max', 'sc_max']
    #     for der_bus_id in scale_factors_pv.keys():
    #         for col in cols:
    #             mask = pv_profiles['bus_id'] == der_bus_id
    #             pv_profiles.loc[mask, col] = (pv_profiles.loc[mask, col] * scale_factors_pv[der_bus_id]).round(2)

    #     # scale bess by factor
    #     cols = ['capacity', 'capacity_a', 'capacity_b', 'capacity_c', 'p_charge_max', 'pa_charge_max', 'pb_charge_max', 'pc_charge_max',
    #             'p_discharge_max', 'pa_discharge_max', 'pb_discharge_max', 'pc_discharge_max', 's_max', 'sa_max', 'sb_max', 'sc_max']
    #     for der_bus_id in scale_factors_bess.keys():
    #         for col in cols:
    #             mask = bess_data['bus_id'] == der_bus_id
    #             bess_data.loc[mask, col] = (bess_data.loc[mask, col] * scale_factors_bess[der_bus_id]).round(2)
    #     bess_data['soc_init'] = 0.5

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

    # # using load_factors to scale the nominal load
    # load_factors = pd.read_csv(f"{folder}/load_factors.csv")
    # load_factors.set_index('timestamp_minute', inplace=True, drop=True)
    # load_factors.index = pd.to_datetime(load_factors.index, unit='m')
    # # resample load_factors from minute to hour
    # load_factors = load_factors.resample('h').mean()
    # load_factors = load_factors.reset_index()
    # load_factors.rename(columns={'timestamp_minute': 'hour'}, inplace=True)
    # load_factors['hour'] = load_factors['hour'].dt.hour
    # # random assign load bus to different load factors
    # seed = 10086
    # random.seed(seed)
    # load_factor_cols = load_factors.columns[load_factors.columns.str.lower().str.contains('load_factor')]
    # load_bus_scale_factors = []
    # def scale_load_profiles(load_buses, load_factors, scale_factor=1, increased_factor=0.15):
    #     total_nominal_load_p = 0
    #     for load_bus in load_buses:
    #         for phase in ['a', 'b', 'c']:
    #             total_nominal_load_p += load_bus[f'pl_{phase}'] if not np.isnan(load_bus[f'pl_{phase}']) else 0
    #     max_total_load_p = 0
    #     while abs((max_total_load_p - total_nominal_load_p)/total_nominal_load_p - increased_factor) >= 0.01:
    #         total_load_p = {}
    #         load_profiles = {}
    #         for load_bus in load_buses:
    #             load_bus_id = load_bus['bus_id']
    #             load_profiles[load_bus_id] = {}
    #             load_factor_col = f'load_factor_{random.randint(1, len(load_factor_cols))}'
    #             for phase in ['a', 'b', 'c']:
    #                 load_profiles[load_bus_id][phase] = {}
    #                 for t in time:
    #                     if t not in total_load_p:
    #                         total_load_p[t] = 0
    #                     load_factor = load_factors.loc[load_factors['hour'] == t, load_factor_col].values[0]
    #                     pl = load_factor * load_bus[f'pl_{phase}'] * scale_factor
    #                     ql = load_factor * load_bus[f'ql_{phase}'] * scale_factor
    #                     load_bus_scale_factors.append(pd.DataFrame(data=[[load_bus_id, t, load_factor*scale_factor]], columns=['bus_id', 'hour', 'load_factor']))
    #                     load_profiles[load_bus_id][phase][t] = {
    #                         f'pl_{phase}': round(pl, 2),
    #                         f'ql_{phase}': round(ql, 2)
    #                     }
    #                     total_load_p[t] += pl if not np.isnan(pl) else 0
    #         max_total_load_p = max(total_load_p.values())
    #         logger.info(f"scale_factor: {scale_factor}, max_total_load_p: {max_total_load_p}, total_nominal_load_p: {total_nominal_load_p}")
    #         scale_factor = scale_factor + (total_nominal_load_p*(1+increased_factor) - max_total_load_p) / max_total_load_p
    #     return load_profiles, scale_factor, max_total_load_p, total_nominal_load_p, load_bus_scale_factors

    # load_profiles, scale_factor, max_total_load_p, total_nominal_load_p, load_bus_scale_factors = scale_load_profiles(load_buses, load_factors)

    # # export scaled load profile
    # flat_data = []
    # for outer_key, outer_value in load_profiles.items():
    #     for middle_key, middle_value in outer_value.items():
    #         for inner_key, inner_value in middle_value.items():
    #             flat_data.append({'bus_id': outer_key, 'phase': middle_key, 'hour': inner_key,
    #                               'p': inner_value[f'pl_{middle_key}'] * 1000, 'q': inner_value[f'ql_{middle_key}'] * 1000})
    # # Create the DataFrame
    # load_profiles_df = pd.DataFrame(flat_data)
    # load_profiles_df.to_csv('scaled_load_profiles.csv', index=False)

    # import scaled load profiles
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
        grid_unit_price_profiles=grid_unit_price_profiles,
        load_profiles=load_profiles,
        gen_profiles=gen_profiles,
        extra_gen_profiles=extra_gen_profiles,
        plot_network=False,
        if_opt_Q=if_opt_Q,
        obj_weights=obj_weights
    )
    return model


INITIAL_STRATEGIES = ["rNLP", "max_binary", "initial_binary"]


def solve_opf_model_mindtpy(model, max_retry=len(INITIAL_STRATEGIES)):
    solver = pyo.SolverFactory("mindtpy")  # mixed integer non-linear
    solver._version_timeout = 5  # however many seconds you choose
    retry = 0
    while retry < max_retry:
        init_strategy = INITIAL_STRATEGIES[retry]
        logger.info(f"using init_strategy as {init_strategy}")
        try:
            results = solver.solve(model, init_strategy=init_strategy, mip_solver="glpk", nlp_solver="ipopt", tee=True)
            break
        except Exception as e:
            retry += 1
            logger.warning(f"mindtpy runtime error: {e}, retry: ")
    else:
        results = "runtime error"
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
    retry = 0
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


class ControlCenter:
    def __init__(self, grid_vm_ip, control_center_ip='10.130.180.229', grid_vm_id=GRID_VM_ID,
                 control_center_vm_id=CONTROL_CENTER_VM_ID):
        self.publish_bus = EventBus(host=control_center_ip, vm_id=control_center_vm_id)
        self.subscribe_bus = EventBus(host=grid_vm_ip, vm_id=grid_vm_id)
        self.soc_queue_name = self.subscribe_bus.declare_queue(BESS_SOCS_ID)
        self.model = None
        self.current_hour = 0
        self.latest_soc = None
        self.latest_self_bess_socs = None
        self.peak_shaving_df = pd.DataFrame()

    def build_opf_model(self, if_opt_Q=False, obj_weights={}, extra_load_scaling_factor=1):
        self.model = build_opf_model(if_opt_Q, obj_weights, extra_load_scaling_factor)

    def fetch_latest_soc(self):
        latest_message = None

        while True:
            method_frame, properties, body = self.subscribe_bus.channel.basic_get(queue=self.soc_queue_name,
                                                                                  auto_ack=True)
            if body:
                tmp = eval(body)
                logger.info(f"{datetime.now()}: {tmp}")
                latest_message = body
            else:
                break

        if latest_message:
            message = eval(latest_message)
            logger.info("Fetched latest SOC data from the queue.")
            logger.info(f"Latest soc from grid vm: {message}")
            logger.info(f"Latest soc calculated by control center: {self.latest_self_bess_socs}")
            self.latest_soc = message.get(DATA_ID, {})
        else:
            logger.warning("No SOC data available in the queue.")
            if self.current_hour == 0:
                logger.warning("First hour, using 0.5 as SOC for all bess.")
                self.latest_soc = {bess_device_id: 0.5 for bess_device_id in BESS_DEVICE_ID_NODE_MAPPINGS.keys()}
            else:
                logger.warning("Not first hour, using SOC from last time opf for all bess.")
                self.latest_soc = self.latest_self_bess_socs.get(DATA_ID, {})

    def run_optimization(self, if_opt_Q=False):
        logger.info(f"Current hour: {self.current_hour}")
        if self.model is None:
            self.build_opf_model(if_opt_Q)

        if self.latest_soc:
            logger.info("Using latest SOC data for optimization.")
            for bess_device_id, soc_value in self.latest_soc.items():
                bess_node_id, bess_phase = BESS_DEVICE_ID_NODE_MAPPINGS[bess_device_id]
                self.model.bess_soc_init[bess_node_id, bess_phase] = soc_value
            logger.info("OPF model initial SOC updated.")
        else:
            logger.warning("No SOC data available. Optimization may use stale or default values.")

        results = solve_opf_model_mindtpy(self.model)
        if not isinstance(results, str):
            if (results.solver.status == SolverStatus.ok) and (
                    results.solver.termination_condition == TerminationCondition.optimal):
                pv_setpoints, bess_setpoints, bess_socs = get_opf_decision_variable_values(self.model,
                                                                                           0)  # also use the first hour for dispatch
                self.latest_self_bess_socs = bess_socs
                obj_value = get_objective_value(self.model)
                logger.info(pv_setpoints)
                logger.info(bess_setpoints)
                logger.info(obj_value)
                self.publish_setpoints(pv_setpoints, bess_setpoints, bess_socs, obj_value)
            elif results.solver.termination_condition == TerminationCondition.infeasible:
                logger.warning("Problem is infeasible, not dispatching")
            else:
                logger.warning(f"Solver Status: {results.solver.status}, not dispatching")
        else:
            logger.warning(results)

        self.model = move_to_next_hour(self.model, if_opt_Q)
        self.current_hour += 1

    def publish_setpoints(self, pv_setpoints, bess_setpoints, bess_socs, obj_value=None):
        self.publish_bus.publish_event(PV_SETPOINTS_ID, pv_setpoints)
        logger.info("PV dispatch setpoints published.")
        self.publish_bus.publish_event(BESS_SETPOINTS_ID, bess_setpoints)
        logger.info("BESS dispatch setpoints published.")

        if obj_value:
            msg = {HOUR_ENDING: self.current_hour, "obj": obj_value}
            # print(obj_value)    #{'energy_cost': 3098.344564191012, 'power_loss': 1.3568604414188188, 'voltage_deviation': 25.350618119219696, 'total': 3125.052042751651}
        else:
            msg = {HOUR_ENDING: self.current_hour, "obj": {}}
        self.publish_bus.publish_event(READY_TO_DISPATCH_ID, msg)
        logger.info("Ready to dispatch signal published.")

    def periodic_optimization(self, if_opt_Q=False):
        logger.info("Running periodic optimization strategy.")
        self.fetch_latest_soc()
        self.run_optimization(if_opt_Q)

    def periodic_peak_shaving(self,
                              peak_shaving_strategy_path=r'cases/csv/cyme_model_ieee123_export/bess_output_increased_load_with_regulator_with_der_100_percent_linear_manual_peak_shaving_with_scaling.csv'):
        logger.info("Running peak shaving strategy.")
        if self.peak_shaving_df.empty:
            self.peak_shaving_df = pd.read_csv(peak_shaving_strategy_path)
        logger.info(f"Current hour: {self.current_hour}")

        ## still use pyomo opf model to solve the problem (for solving power flow), but fix the decisition variables to the peak shaving strategy
        self.model = set_decision_variables(self.model, self.peak_shaving_df)
        self.model = convert_to_linear_model(self.model)
        results = solve_opf_model_glpk(self.model)
        if not isinstance(results, str):
            if (results.solver.status == SolverStatus.ok) and (
                    results.solver.termination_condition == TerminationCondition.optimal):
                pv_setpoints, bess_setpoints, bess_socs = get_peak_shaving_decision_variable_values(
                    self.peak_shaving_df, 0, self.model)
                self.latest_self_bess_socs = bess_socs
                obj_value = get_objective_value(self.model)
                logger.info(pv_setpoints)
                logger.info(bess_setpoints)
                logger.info(obj_value)
                self.publish_setpoints(pv_setpoints, bess_setpoints, bess_socs, obj_value)
            elif results.solver.termination_condition == TerminationCondition.infeasible:
                logger.warning("Problem is infeasible, still dispatching under peak shaving strategy")
            else:
                logger.warning(f"Solver Status: {results.solver.status}, still dispatching under peak shaving strategy")
        else:
            logger.warning(results)

        self.model = move_to_next_hour(self.model)
        self.peak_shaving_df['hour'] -= 1
        self.peak_shaving_df['hour'] += 24
        self.peak_shaving_df['hour'] %= 24
        self.current_hour += 1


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


if __name__ == "__main__":
    strategy = 'opf'
    # strategy = 'peak_shaving'
    if_opt_Q = True
    obj_weights = {
        'energy_cost': 1,
        'voltage_violation': 1
    }

    freq_in_minute = 10
    grid_vm_ip = '10.130.180.228'
    control_center_ip = '10.130.180.229'

    # # debug for PV issue
    # PV_251A = {}
    # model = build_opf_model(if_opt_Q)
    # for i in range(17):
    #     model = move_to_next_hour(model, if_opt_Q)
    # results = solve_opf_model_mindtpy(model)
    # pv_setpoints, bess_setpoints, bess_socs = get_opf_decision_variable_values(model, 0)
    # PV_251A[i] = pv_setpoints[DATA_ID]['PV_251A'][ACTIVE_POWER_LABEL]

    control_center = ControlCenter(grid_vm_ip, control_center_ip)
    control_center.build_opf_model(if_opt_Q, obj_weights)

    import time

    try:
        while True:
            start_time = time.time()
            if strategy.lower() == 'opf':
                control_center.periodic_optimization(if_opt_Q)
            else:
                control_center.periodic_peak_shaving()
            elapsed_time = time.time() - start_time
            sleep_duration = max(0, freq_in_minute * 60 - elapsed_time)
            logger.info(f"Waiting for {sleep_duration:.2f} seconds before next optimization...")
            time.sleep(sleep_duration)
    except KeyboardInterrupt:
        logger.info("Stopping consumer...")
    finally:
        control_center.subscribe_bus.channel.connection.close()
        control_center.publish_bus.channel.connection.close()