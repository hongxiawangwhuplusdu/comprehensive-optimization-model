import pandas as pd
import numpy as np
from pyomo.environ import value
import xlsxwriter
import plotly.graph_objects as go
from plotly.subplots import make_subplots


#voltage
v_squared_data = {}
for index in sorted(model.v_squared.keys()):
    bus, phase, t = index
    if (bus, phase) not in v_squared_data:
        v_squared_data[(bus, phase)] = []
    v_squared_data[(bus, phase)].append(value(model.v_squared[bus, phase, t]))

voltage_data = {key: [np.sqrt(v) for v in values] for key, values in v_squared_data.items()}

#QV CURVE
# QV_V1_data = {}
# for index in sorted(model.gen_qv_V1.keys()):
#     bus, phase, t = index
#     if (bus, phase) not in QV_V1_data:
#         QV_V1_data[(bus, phase)] = []
#     QV_V1_data[(bus, phase)].append(value(model.gen_qv_V1[bus, phase, t]))

# QV_V1_data = {key: [v for v in values] for key, values in QV_V1_data.items()}

# QV_V2_data = {}
# for index in sorted(model.gen_qv_V2.keys()):
#     bus, phase, t = index
#     if (bus, phase) not in QV_V2_data:
#         QV_V2_data[(bus, phase)] = []
#     QV_V2_data[(bus, phase)].append(value(model.gen_qv_V2[bus, phase, t]))  

# QV_V2_data = {key: [v for v in values] for key, values in QV_V2_data.items()}  

# QV_V3_data = {}
# for index in sorted(model.gen_qv_V3.keys()):
#     bus, phase, t = index
#     if (bus, phase) not in QV_V3_data:
#         QV_V3_data[(bus, phase)] = []
#     QV_V3_data[(bus, phase)].append(value(model.gen_qv_V3[bus, phase, t]))

# QV_V3_data = {key: [v for v in values] for key, values in QV_V3_data.items()}  

# QV_V4_data = {}
# for index in sorted(model.gen_qv_V4.keys()):
#     bus, phase, t = index
#     if (bus, phase) not in QV_V4_data:
#         QV_V4_data[(bus, phase)] = []
#     QV_V4_data[(bus, phase)].append(value(model.gen_qv_V4[bus, phase, t]))  

# QV_V4_data = {key: [v for v in values] for key, values in QV_V4_data.items()}  

# Create interactive plot
fig = go.Figure()
for node, voltages in voltage_data.items():
    fig.add_trace(go.Scatter(x=list(range(24)), y=voltages, mode='lines', name=f'Node {node[0]} Phase {node[1]}'))

fig.update_layout(
    title='Voltage at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='Voltage (p.u.)',
    legend_title='Nodes and Phases',
    hovermode='x unified'
)
# Save to HTML
fig.write_html('voltage_plot.html')


# PV reactive output
pv_reactive_output_data = {}
for index in sorted(model.gen_q.keys()):
    bus, phase, t = index
    if (bus, phase) not in pv_reactive_output_data:
        pv_reactive_output_data[(bus, phase)] = []
    pv_reactive_output_data[(bus, phase)].append(value(model.gen_q[bus, phase, t])*1000)



fig = go.Figure()
for node, outputs in pv_reactive_output_data.items():
    fig.add_trace(go.Scatter(x=list(range(24)), y=outputs, mode='lines', name=f'Node {node[0]} Phase {node[1]}'))

fig.update_layout(
    title='PV Reactive Output at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='Output (p.u.)',
    legend_title='Nodes and Phases/kW',
    hovermode='x unified'
)   
fig.write_html('pv_reactive_output_plot.html')

pv_output_data = {}
for index in sorted(model.gen_p.keys()):
    bus, phase, t = index
    if (bus, phase) not in pv_output_data:
        pv_output_data[(bus, phase)] = []
    pv_output_data[(bus, phase)].append(value(model.gen_p[bus, phase, t])*1000)



fig = go.Figure()
for node, outputs in pv_output_data.items():
    fig.add_trace(go.Scatter(x=list(range(24)), y=outputs, mode='lines', name=f'Node {node[0]} Phase {node[1]}'))

fig.update_layout(
    title='PV Output at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='Output (p.u.)',
    legend_title='Nodes and Phases/kW',
    hovermode='x unified'
)   
fig.write_html('pv_output_plot.html')

# BESS CHARGE
bess_charge_data = {}
for index in sorted(model.bess_charge_p.keys()):
    bus, phase, t = index
    if (bus, phase) not in bess_charge_data:
        bess_charge_data[(bus, phase)] = []
    bess_charge_data[(bus, phase)].append(value(model.bess_charge_p[bus, phase, t])*1000)


fig = go.Figure()
fig = make_subplots(rows=3, cols=1)
bess_list = list(bess_charge_data.items())

for i in range(3):  # First three BESS
    node, outputs = bess_list[i]
    fig.add_trace(
        go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', 
                   name=f'Node {node[0]} Phase {node[1]}'),
        row=1, col=1
    )

for i in range(3, 6):  # Next three BESS
    node, outputs = bess_list[i]
    fig.add_trace(
        go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', 
                   name=f'Node {node[0]} Phase {node[1]}'),
        row=2, col=1
    )

for i in range(6, 9):  # Next three BESS
    node, outputs = bess_list[i]
    fig.add_trace(
        go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', 
                   name=f'Node {node[0]} Phase {node[1]}'),
        row=3, col=1
    )

fig.update_layout(
    title='BESS Charge at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='Charge (kW)',
    legend_title='Nodes and Phases/kW',
    hovermode='x unified'
)
fig.write_html('bess_charge_plot.html')


# BESS DISCHARGE                            
bess_discharge_data = {}
for index in sorted(model.bess_discharge_p.keys()):
    bus, phase, t = index
    if (bus, phase) not in bess_discharge_data:
        bess_discharge_data[(bus, phase)] = []
    bess_discharge_data[(bus, phase)].append(value(model.bess_discharge_p[bus, phase, t])*1000)

fig = go.Figure()
fig = make_subplots(rows=3, cols=1)
bess_list = list(bess_discharge_data.items())

for i in range(3):  # First three BESS
    node, outputs = bess_list[i]
    fig.add_trace(
        go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', 
                   name=f'Node {node[0]} Phase {node[1]}'),
        row=1, col=1
    )

for i in range(3, 6):  # Next three BESS
    node, outputs = bess_list[i]
    fig.add_trace(
        go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', 
                   name=f'Node {node[0]} Phase {node[1]}'),
        row=2, col=1
    )

for i in range(6, 9):  # Next three BESS
    node, outputs = bess_list[i]
    fig.add_trace(
        go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', 
                   name=f'Node {node[0]} Phase {node[1]}'),
        row=3, col=1
    )
fig.update_layout(
    title='BESS Discharge at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='Discharge (p.u.)',
    legend_title='Nodes and Phases/kW',
    hovermode='x unified'
)
fig.write_html('bess_discharge_plot.html')


# BESS SOC
bess_soc_data = {}
for index in model.bess_soc:
    bus, phase, t = index
    if (bus, phase) not in bess_soc_data:           
        bess_soc_data[(bus, phase)] = []
    bess_soc_data[(bus, phase)].append(value(model.bess_soc[bus, phase, t]))
  

fig = go.Figure()
bar_width = 0.06  # Adjust bar width for visibility

for node, outputs in bess_soc_data.items():
    fig.add_trace(go.Bar(
        x=list(range(24)), 
        y=outputs, 
        name=f'Node {node[0]} Phase {node[1]}',
        width=[bar_width] * 24  # Keep bar width uniform
    ))

fig.update_layout(  
    title='BESS SOC at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='SOC (p.u.)',
    legend_title='Nodes and Phases',
    hovermode='x unified'
)
fig.write_html('bess_soc_plot.html')

#SWITCH STATE
switch_state_data = {}
for index in sorted(model.switch_state.keys()):
    from_bus, to_bus, phase, t = index
    if (from_bus, to_bus, phase) not in switch_state_data:
        switch_state_data[(from_bus, to_bus, phase)] = []
    switch_state_data[(from_bus, to_bus, phase)].append(value(model.switch_state[from_bus, to_bus, phase, t]))



fig = go.Figure()
for node, outputs in switch_state_data.items():
    fig.add_trace(go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', name=f'Node {node[0]} to node {node[1]} phase {node[2]}'))   

fig.update_layout(
    title='Switch State at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='State',
    legend_title='Nodes and Phases',
    hovermode='x unified'
)   
fig.write_html('switch_state_plot.html')

#REGULATOR TAP
regulator_tap_data = {}
for index in sorted(model.regulator_tap.keys()):               
    from_bus, to_bus,phase, t = index
    if (from_bus, to_bus, phase) not in regulator_tap_data:
        regulator_tap_data[(from_bus, to_bus, phase)] = []
    regulator_tap_data[(from_bus, to_bus, phase)].append(value(model.regulator_tap[from_bus, to_bus, phase, t]))          


fig = go.Figure()
for node, outputs in regulator_tap_data.items():
    fig.add_trace(go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', name=f'Node {node[0]} to node {node[1]} phase {node[2]}'))

fig.update_layout(
    title='Regulator Tap at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='Tap',
    legend_title='Nodes and Phases',
    hovermode='x unified'   
)
fig.write_html('regulator_tap_plot.html')

cap_state_data = {}
for index in sorted(model.cap_state.keys()):               
    bus, t = index
    if (bus) not in cap_state_data:
        cap_state_data[bus] = []
    cap_state_data[bus].append(value(model.cap_state[bus, t]))          


fig = go.Figure()
for node, outputs in cap_state_data.items():
    fig.add_trace(go.Scatter(x=list(range(24)), y=outputs, mode='lines', line_shape='hv', name=f'Node {node}'))

fig.update_layout(
    title='Capacitor State at Each Node for Each Hour',
    xaxis_title='Hour',
    yaxis_title='State',
    legend_title='Nodes and Phases',
    hovermode='x unified'   
)
fig.write_html('cap_state_plot.html')

# Create a Pandas Excel writer using openpyxl as the engine
writer = pd.ExcelWriter('regulator_switch_cap.xlsx', engine='xlsxwriter')


df = pd.DataFrame(voltage_data)
df.to_excel(writer, sheet_name='voltage_data')

df = pd.DataFrame(pv_output_data)
df.to_excel(writer, sheet_name='pv_output_data')

df = pd.DataFrame(pv_reactive_output_data)
df.to_excel(writer, sheet_name='pv_reactive_output_data')

df = pd.DataFrame(bess_charge_data)
df.to_excel(writer, sheet_name='bess_charge_data')

df = pd.DataFrame(bess_discharge_data)
df.to_excel(writer, sheet_name='bess_discharge_data')

df = pd.DataFrame(bess_soc_data)
df.to_excel(writer, sheet_name='bess_soc_data')

df = pd.DataFrame(switch_state_data)
df.to_excel(writer, sheet_name='switch_state_data')

df = pd.DataFrame(regulator_tap_data)
df.to_excel(writer, sheet_name='regulator_tap_data')

df = pd.DataFrame(cap_state_data)
df.to_excel(writer, sheet_name='cap_state_data')

# df = pd.DataFrame(QV_V1_data)
# df.to_excel(writer, sheet_name='QV_V1_data')

# df = pd.DataFrame(QV_V2_data)
# df.to_excel(writer, sheet_name='QV_V2_data')

# df = pd.DataFrame(QV_V3_data)
# df.to_excel(writer, sheet_name='QV_V3_data')    

# df = pd.DataFrame(QV_V4_data)
# df.to_excel(writer, sheet_name='QV_V4_data')



writer.close()
