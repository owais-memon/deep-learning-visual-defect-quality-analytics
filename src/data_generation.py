import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "business")

def ensure_directory():
    os.makedirs(DATA_DIR, exist_ok=True)

def generate_machines():
    machines = [
        {"machine_id": "MCH-001", "machine_name": "Hot Rolling Mill A", "machine_type": "Hot Rolling", "installation_date": "2020-03-15", "location": "Zone 1", "downtime_cost_per_hour": 500.0},
        {"machine_id": "MCH-002", "machine_name": "Cold Rolling Mill B", "machine_type": "Cold Rolling", "installation_date": "2021-06-20", "location": "Zone 1", "downtime_cost_per_hour": 450.0},
        {"machine_id": "MCH-003", "machine_name": "Finishing Line C (High Risk)", "machine_type": "Finishing", "installation_date": "2018-11-05", "location": "Zone 2", "downtime_cost_per_hour": 600.0},
        {"machine_id": "MCH-004", "machine_name": "Galvanizing Line D", "machine_type": "Coating", "installation_date": "2022-01-10", "location": "Zone 2", "downtime_cost_per_hour": 550.0},
        {"machine_id": "MCH-005", "machine_name": "Slitting Line E", "machine_type": "Cutting", "installation_date": "2019-08-22", "location": "Zone 3", "downtime_cost_per_hour": 400.0},
    ]
    df = pd.DataFrame(machines)
    df.to_csv(os.path.join(DATA_DIR, "machines.csv"), index=False)
    print(f"Generated {len(df)} machines.")
    return df

def generate_products():
    products = [
        {"product_id": "PRD-101", "product_name": "Steel Coil Standard 2mm", "cost_per_unit": 120.0, "rework_cost_per_unit": 35.0, "inspection_cost_per_unit": 5.0},
        {"product_id": "PRD-102", "product_name": "Heavy Steel Plate 10mm", "cost_per_unit": 250.0, "rework_cost_per_unit": 70.0, "inspection_cost_per_unit": 8.0},
        {"product_id": "PRD-103", "product_name": "Galvanized Steel Sheet 1.5mm", "cost_per_unit": 180.0, "rework_cost_per_unit": 50.0, "inspection_cost_per_unit": 6.0},
        {"product_id": "PRD-104", "product_name": "Precision Rolled Strip 0.8mm", "cost_per_unit": 210.0, "rework_cost_per_unit": 60.0, "inspection_cost_per_unit": 7.0},
    ]
    df = pd.DataFrame(products)
    df.to_csv(os.path.join(DATA_DIR, "products.csv"), index=False)
    print(f"Generated {len(df)} products.")
    return df

def generate_production_data(num_runs=1500):
    start_date = datetime(2025, 1, 1)
    machines = ["MCH-001", "MCH-002", "MCH-003", "MCH-004", "MCH-005"]
    products = ["PRD-101", "PRD-102", "PRD-103", "PRD-104"]
    shifts = ["Morning", "Evening", "Night"]
    
    production_records = []
    process_records = []
    defect_records = []
    cost_records = []
    
    defect_types = ["Crazing", "Inclusion", "Patches", "Pitted Surface", "Rolled-in Scale", "Scratches"]

    for i in range(1, num_runs + 1):
        prod_id = f"PROD-{i:05d}"
        run_date = start_date + timedelta(hours=i * 6)
        machine_id = np.random.choice(machines, p=[0.2, 0.2, 0.25, 0.18, 0.17])
        product_id = random.choice(products)
        shift = random.choice(shifts)
        batch_id = f"BATCH-{random.randint(1000, 9999)}"
        
        units_produced = random.randint(200, 500)
        inspection_units = int(units_produced * random.uniform(0.1, 0.2)) # Inspect 10-20%
        
        # Base process parameters
        base_temp = 1150.0 if "MCH-001" in machine_id or "MCH-003" in machine_id else 850.0
        temp = np.random.normal(base_temp, 45.0)
        speed = np.random.normal(12.0, 2.5) # m/s
        pressure = np.random.normal(150.0, 15.0) # bar
        maint_days = random.randint(1, 120)
        
        # Inject correlation: MCH-003 or High maintenance days -> more downtime
        downtime_prob = 0.15 + (0.2 if machine_id == "MCH-003" else 0.0) + (0.1 if maint_days > 90 else 0.0)
        downtime_mins = int(np.random.exponential(30)) if random.random() < downtime_prob else 0
        
        # Inject defect probability
        defect_prob = 0.05
        if machine_id == "MCH-003":
            defect_prob += 0.08
        if shift == "Night":
            defect_prob += 0.03
        if temp > 1220.0 or temp < 780.0:
            defect_prob += 0.07
        if speed > 15.0:
            defect_prob += 0.06

        has_defect = random.random() < defect_prob
        defective_units = int(inspection_units * random.uniform(0.05, 0.35)) if has_defect else 0
        
        production_records.append({
            "production_id": prod_id,
            "date": run_date.strftime("%Y-%m-%d %H:%M:%S"),
            "machine_id": machine_id,
            "product_id": product_id,
            "batch_id": batch_id,
            "shift": shift,
            "units_produced": units_produced,
            "inspection_units": inspection_units,
            "defective_units": defective_units
        })
        
        process_records.append({
            "measurement_id": f"MEAS-{i:05d}",
            "production_id": prod_id,
            "temperature": round(temp, 2),
            "machine_speed": round(speed, 2),
            "pressure": round(pressure, 2),
            "downtime_minutes": downtime_mins,
            "maintenance_days_since": maint_days
        })
        
        if defective_units > 0:
            # Determine defect type based on process anomalies
            if temp > 1200.0:
                d_type = "Crazing"
            elif speed > 14.5:
                d_type = "Scratches"
            elif pressure > 165.0 or pressure < 135.0:
                d_type = "Pitted Surface"
            elif machine_id == "MCH-003":
                d_type = np.random.choice(["Rolled-in Scale", "Inclusion", "Patches"])
            else:
                d_type = random.choice(defect_types)
                
            conf_score = round(random.uniform(0.75, 0.99), 4)
            
            # Severity logic
            if defective_units > 15 or conf_score > 0.92:
                severity = "High"
                scrap_ratio = random.uniform(0.5, 0.8)
            elif defective_units > 7:
                severity = "Medium"
                scrap_ratio = random.uniform(0.2, 0.5)
            else:
                severity = "Low"
                scrap_ratio = random.uniform(0.0, 0.2)
                
            scrap_units = int(defective_units * scrap_ratio)
            rework_units = defective_units - scrap_units
            
            defect_records.append({
                "defect_id": f"DEF-{len(defect_records)+1:05d}",
                "production_id": prod_id,
                "defect_type": d_type,
                "confidence_score": conf_score,
                "severity": severity,
                "rework_units": rework_units,
                "scrap_units": scrap_units
            })
            
            # Calculate Costs
            p_info = next(p for p in generate_products_dict() if p["product_id"] == product_id)
            m_info = next(m for m in generate_machines_dict() if m["machine_id"] == machine_id)
            
            scrap_cost = scrap_units * p_info["cost_per_unit"]
            rework_cost = rework_units * p_info["rework_cost_per_unit"]
            downtime_cost = (downtime_mins / 60.0) * m_info["downtime_cost_per_hour"]
            inspection_cost = inspection_units * p_info["inspection_cost_per_unit"]
            total_coq = scrap_cost + rework_cost + downtime_cost + inspection_cost
            
            cost_records.append({
                "production_id": prod_id,
                "scrap_cost": round(scrap_cost, 2),
                "rework_cost": round(rework_cost, 2),
                "downtime_cost": round(downtime_cost, 2),
                "inspection_cost": round(inspection_cost, 2),
                "total_quality_cost": round(total_coq, 2)
            })

    pd.DataFrame(production_records).to_csv(os.path.join(DATA_DIR, "production.csv"), index=False)
    pd.DataFrame(process_records).to_csv(os.path.join(DATA_DIR, "process_measurements.csv"), index=False)
    pd.DataFrame(defect_records).to_csv(os.path.join(DATA_DIR, "defects.csv"), index=False)
    pd.DataFrame(cost_records).to_csv(os.path.join(DATA_DIR, "quality_costs.csv"), index=False)

    print(f"Generated {len(production_records)} production runs, {len(defect_records)} defects, and {len(cost_records)} cost entries.")

def generate_machines_dict():
    return [
        {"machine_id": "MCH-001", "downtime_cost_per_hour": 500.0},
        {"machine_id": "MCH-002", "downtime_cost_per_hour": 450.0},
        {"machine_id": "MCH-003", "downtime_cost_per_hour": 600.0},
        {"machine_id": "MCH-004", "downtime_cost_per_hour": 550.0},
        {"machine_id": "MCH-005", "downtime_cost_per_hour": 400.0},
    ]

def generate_products_dict():
    return [
        {"product_id": "PRD-101", "cost_per_unit": 120.0, "rework_cost_per_unit": 35.0, "inspection_cost_per_unit": 5.0},
        {"product_id": "PRD-102", "cost_per_unit": 250.0, "rework_cost_per_unit": 70.0, "inspection_cost_per_unit": 8.0},
        {"product_id": "PRD-103", "cost_per_unit": 180.0, "rework_cost_per_unit": 50.0, "inspection_cost_per_unit": 6.0},
        {"product_id": "PRD-104", "cost_per_unit": 210.0, "rework_cost_per_unit": 60.0, "inspection_cost_per_unit": 7.0},
    ]

if __name__ == "__main__":
    ensure_directory()
    generate_machines()
    generate_products()
    generate_production_data()
    print("Synthetic dataset generation complete!")
