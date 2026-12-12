# app.py
import streamlit as st
import plotly.graph_objects as go
from calculator import run_simulation

# --- Page Configuration ---
st.set_page_config(page_title="Well Salinity Predictor", page_icon="💧", layout="centered")

# --- Header ---
st.title("💧 Well Salinity Risk Assessment")
st.markdown("""
This tool predicts how long your borehole water will remain safe for irrigation. 
Enter the details of your well below to see a 15-year forecast.
""")

st.divider()

# --- Inputs ---
st.subheader("Well Details")
col1, col2, col3 = st.columns(3)

with col1:
    distance = st.number_input("Distance to Coast (meters)", min_value=10, max_value=10000, value=500, step=50)
with col2:
    depth = st.number_input("Well Depth (meters)", min_value=10, max_value=300, value=60, step=5)
with col3:
    pumping = st.number_input("Pumping Rate (m³/day)", min_value=1, max_value=100, value=10, step=1)

st.divider()

# --- Run Button ---
if st.button("Run Assessment", type="primary", use_container_width=True):
    
    with st.spinner("Running groundwater model..."):
        # Call our adapter function
        years, salinity, threshold, unsafe_year = run_simulation(distance, depth, pumping)
        
    # --- Display Results ---
    st.subheader("Results")
    
    if unsafe_year is not None:
        st.error(f"⚠️ **Warning:** Based on these parameters, your well water will exceed the safe irrigation threshold in **{unsafe_year} years**.")
    else:
        st.success(f"✅ **Good News:** Your well is predicted to stay within safe salinity limits for more than 15 years.")

    # --- Build the Plot ---
    fig = go.Figure()

    # Add the Salinity Line
    fig.add_trace(go.Scatter(
        x=years, 
        y=salinity, 
        mode='lines+markers', 
        name='Salinity Level',
        line=dict(color='royalblue', width=3)
    ))

    # Add the Safety Threshold Line
    fig.add_trace(go.Scatter(
        x=[0, 15], 
        y=[threshold, threshold], 
        mode='lines', 
        name='Irrigation Limit (1000 mg/L)',
        line=dict(color='red', width=2, dash='dash')
    ))

    # Format the chart
    fig.update_layout(
        title="Water Quality Over Time",
        xaxis_title="Years from Now",
        yaxis_title="Salinity (mg/L TDS)",
        hovermode="x unified",
        margin=dict(l=0, r=0, t=40, b=0)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # --- Add an explanation ---
    with st.expander("What does this mean?"):
        st.write("""
        *   **Salinity (mg/L TDS):** Total Dissolved Solids. When this gets too high, plants cannot absorb water, and crop yields drop.
        *   **The Red Line (1000 mg/L):** This is the generally accepted limit for safe irrigation of most crops.
        *   **The Blue Line:** This is the predicted salinity of your well over the next 15 years based on heavy pumping drawing saltwater inland.
        """)

# Footer
st.markdown("---")
st.caption("Powered by the SWI (Seawater Intrusion) Open-Source Solver.")