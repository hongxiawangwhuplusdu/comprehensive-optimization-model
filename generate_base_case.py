import pandas as pd
import sys

# sys.path.append(r'F:\DERMS')
from ezcyme.ezcyme import EzCyme

bus_ids = ['150', '149', '1', '2', '3', '4', '5', '6', '7', '8', '12', '13', '152', '52', '53', '54', '55', '56', '57', '58', '59', '60', '160', '67', '68', '69', '70', '71', '72', '73', '74', '75', '76', '77', '78', '79', '80', '81', '82', '83', '84', '85', '86', '87', '88', '89', '90', '91', '92', '93', '94', '95', '228', '96', '97', '197', '101', '102', '103', '104', '105', '106', '107', '108', '109', '110', '111', '112', '113', '114', '300', '350', '98', '99', '100', '450', '450-451', '61', '610', '62', '63', '64', '65', '66', '18', '135', '35', '36', '37', '38', '39', '40', '41', '42', '43', '44', '45', '46', '47', '48', '49', '50', '51', '151', '19', '20', '21', '22', '23', '24', '25', '26', '27', '33', '31', '32', '28', '29', '30', '250', '251', '34', '15', '16', '17', '9', '14', '10', '11']
time = [18]
extra_scale_factor = 1.05

cyme = EzCyme(r'C:\Users\DER-MAN-CYME-User\Desktop\DU\derms_demo\manual_peak_shaving_18h_archive.sxst')
phase_enums = [cyme.cympy.enums.Phase.A, cyme.cympy.enums.Phase.B, cyme.cympy.enums.Phase.C,
               cyme.cympy.enums.Phase.AB, cyme.cympy.enums.Phase.AC, cyme.cympy.enums.Phase.BC, cyme.cympy.enums.Phase.ABC]

# # applied manually, so no need to set again
# pv_output_dict_hour18 = {'PV_251A': 2.48, 'PV_251B': 2.48, 'PV_251C': 2.48, 'PV_66A': 2.48, 'PV_66B': 2.48, 'PV_66C': 2.48, 'PV_450-451A': 2.48, 'PV_450-451B': 2.48, 'PV_450-451C': 2.48}
# bess_output_dict_hour18 = {'BESS_251A': 4.32, 'BESS_251B': 4.32, 'BESS_251C': 4.32, 'BESS_66A': 3.96, 'BESS_66B': 3.96, 'BESS_66C': 3.96, 'BESS_450-451A': 3.96, 'BESS_450-451B': 3.96, 'BESS_450-451C': 3.96}

scaled_load_profiles_df = pd.read_csv(f'cases/csv/cyme_model_ieee123_export/scaled_load_profiles_archive.csv')
scaled_load_profiles_df['p_kw'] = scaled_load_profiles_df['p_kw'] * extra_scale_factor
scaled_load_profiles_df['q_kvar'] = scaled_load_profiles_df['q_kvar'] * extra_scale_factor

load_device_ids = scaled_load_profiles_df['device_id'].unique().tolist()

load_kw_kvar_dict = {}
for load_device_id in load_device_ids:
    load_kw_kvar_dict[load_device_id] = {}
    load = cyme.cympy.study.GetLoad(load_device_id, cyme.cympy.enums.LoadType.Spot)
    for phase_enum in phase_enums:
        try:
            kw = float(load.GetValue('LoadValue.KW', load_device_id, phase_enum))
            kvar = float(load.GetValue('LoadValue.KVAR', load_device_id, phase_enum))
            load_kw_kvar_dict[load_device_id][phase_enum] = {'kw': kw, 'kvar': kvar}
        except Exception as e:
            # print(e)
            pass

nodes_voltage_dfs = []
for hour in time:
    device_ids = scaled_load_profiles_df['device_id'].unique().tolist()
    for device_id in device_ids:
        load = cyme.cympy.study.GetLoad(device_id, cyme.cympy.enums.LoadType.Spot)
        phase_enums = list(load_kw_kvar_dict[device_id].keys())
        for phase_enum in phase_enums:
            load.SetValue(load_kw_kvar_dict[device_id][phase_enum]['kw']*extra_scale_factor, 'LoadValue.KW', device_id, phase_enum)
            load.SetValue(load_kw_kvar_dict[device_id][phase_enum]['kvar']*extra_scale_factor, 'LoadValue.KVAR', device_id, phase_enum)
    cyme.load_flow()
    nodes_voltage = cyme.get_nodes_voltage(bus_ids)
    nodes_voltage['hour'] = hour
    nodes_voltage_dfs.append(nodes_voltage)
cyme.save_study(r'C:\Users\DER-MAN-CYME-User\Desktop\DU\derms_demo\test.sxst')

nodes_voltage_df = pd.concat(nodes_voltage_dfs, ignore_index=True)
# nodes_voltage_df.to_csv('nodes_voltage_with_load_factors_with_der_100_percent_manual_peak_shaving_18h.csv', index=False)