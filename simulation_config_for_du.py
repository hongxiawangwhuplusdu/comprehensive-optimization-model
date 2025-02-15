# message identifiers
GRID_VM_ID = "grid_model"
CONTROL_CENTER_VM_ID = "control_center"
BESS_SETPOINTS_ID = "bess_setpoints"
PV_SETPOINTS_ID = "pv_setpoints"
READY_TO_DISPATCH_ID = "ready_to_dispatch"
BESS_SOCS_ID = "bess_socs"
DATA_ID = "data"
HOUR_ENDING = "hour_ending"

# message labels
ACTIVE_POWER_LABEL = "active_power"
REACTIVE_POWER_LABEL = "reactive_power"
PH_A_LABEL = "phase A"
PH_B_LABEL = "phase B"
PH_C_LABEL = "phase C"

# message templates
pv_setpoints_template = {
        DATA_ID: {"pv1": {ACTIVE_POWER_LABEL: {PH_A_LABEL: 50.0, PH_B_LABEL: 80.0, PH_C_LABEL: 90.0},
                          REACTIVE_POWER_LABEL: {PH_A_LABEL: 25.0, PH_B_LABEL: 40.0, PH_C_LABEL: 45.0}},
                  "pv2": {ACTIVE_POWER_LABEL: {PH_A_LABEL: 50.0, PH_B_LABEL: 80.0, PH_C_LABEL: 90.0},
                          REACTIVE_POWER_LABEL: {PH_A_LABEL: 25.0, PH_B_LABEL: 40.0, PH_C_LABEL: 45.0}}}}  # values in kW/kVAr; float; published by CONTROL_CENTER_VM

bess_setpoints_template = {
        DATA_ID: {"bess1": {ACTIVE_POWER_LABEL: {PH_A_LABEL: 50.0, PH_B_LABEL: 80.0, PH_C_LABEL: 90.0},
                            REACTIVE_POWER_LABEL: {PH_A_LABEL: 25.0, PH_B_LABEL: 40.0, PH_C_LABEL: 45.0}},
                  "bess2": {ACTIVE_POWER_LABEL: {PH_A_LABEL: 50.0, PH_B_LABEL: 80.0, PH_C_LABEL: 90.0},
                            REACTIVE_POWER_LABEL: {PH_A_LABEL: 25.0, PH_B_LABEL: 40.0, PH_C_LABEL: 45.0}}}}  # values in kW/kVAr; float; published by CONTROL_CENTER_VM

bess_socs_template = {
        HOUR_ENDING: 0,
        DATA_ID: {"bess1": 0.5,
                  "bess2": 0.8}}  # values in [0, 1]; float; published by GRID_VM

ready_to_dispatch_template = {
        HOUR_ENDING: 1,
        "obj": {
                    "energy_cost": 1,
                    "power_loss": 1,
                    "voltage_deviation": 1
        }
}  # empty message; published by CONTROL_CENTER_VM
