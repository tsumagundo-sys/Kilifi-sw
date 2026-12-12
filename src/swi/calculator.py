# calculator.py
import numpy as np
import time
from swi.config import load_config
from swi.runner import run

def run_simulation(distance_m, depth_m, pumping_rate_m3day):
    """
    This is a placeholder for your actual solver. 
    Right now, it uses a simplified mathematical curve to simulate the output 
    so we can build the app. You will replace the logic inside this function 
    with a call to your actual solver (e.g., from runner.py or coupled.py).
    """
    
    # Simulate a simulation taking a moment to run
    time.sleep(1) 
    
    years = np.arange(0, 16) # Simulate for 15 years
    
    # A simplified fake physics model for demonstration:
    # Closer to coast = starts saltier. Deeper well = worse. More pumping = faster salinization.
    base_salinity = 200 # mg/L
    coast_factor = np.maximum(0, 3000 - distance_m) / 50
    depth_factor = depth_m * 2
    pump_factor = pumping_rate_m3day * 1.5
    
    salinity = []
    current_sal = base_salinity + coast_factor + depth_factor
    
    for year in years:
        # Salinity increases over time based on pumping
        current_sal += (pump_factor * 0.5) * (1 + (year * 0.1)) 
        salinity.append(current_sal)
        
    salinity = np.array(salinity)
    
    # The threshold for safe irrigation (approx 1000 mg/L TDS)
    threshold = 1000
    
    # Find when it crosses the threshold
    unsafe_years = np.where(salinity > threshold)[0]
    years_until_unsafe = unsafe_years[0] if len(unsafe_years) > 0 else None
    
    return years, salinity, threshold, years_until_unsafe