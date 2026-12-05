-- Manufacturing Quality & Cost Analytics Database Schema

DROP TABLE IF EXISTS quality_costs CASCADE;
DROP TABLE IF EXISTS defects CASCADE;
DROP TABLE IF EXISTS process_measurements CASCADE;
DROP TABLE IF EXISTS production CASCADE;
DROP TABLE IF EXISTS products CASCADE;
DROP TABLE IF EXISTS machines CASCADE;

-- 1. Machines Table
CREATE TABLE machines (
    machine_id VARCHAR(50) PRIMARY KEY,
    machine_name VARCHAR(100) NOT NULL,
    machine_type VARCHAR(50) NOT NULL,
    installation_date DATE,
    location VARCHAR(50),
    downtime_cost_per_hour DECIMAL(10, 2) NOT NULL
);

-- 2. Products Table
CREATE TABLE products (
    product_id VARCHAR(50) PRIMARY KEY,
    product_name VARCHAR(100) NOT NULL,
    cost_per_unit DECIMAL(10, 2) NOT NULL,
    rework_cost_per_unit DECIMAL(10, 2) NOT NULL,
    inspection_cost_per_unit DECIMAL(10, 2) NOT NULL
);

-- 3. Production Table
CREATE TABLE production (
    production_id VARCHAR(50) PRIMARY KEY,
    date TIMESTAMP NOT NULL,
    machine_id VARCHAR(50) REFERENCES machines(machine_id),
    product_id VARCHAR(50) REFERENCES products(product_id),
    batch_id VARCHAR(50) NOT NULL,
    shift VARCHAR(20) NOT NULL,
    units_produced INT NOT NULL,
    inspection_units INT NOT NULL,
    defective_units INT NOT NULL
);

-- 4. Process Measurements Table
CREATE TABLE process_measurements (
    measurement_id VARCHAR(50) PRIMARY KEY,
    production_id VARCHAR(50) REFERENCES production(production_id),
    temperature DECIMAL(8, 2),
    machine_speed DECIMAL(8, 2),
    pressure DECIMAL(8, 2),
    downtime_minutes INT DEFAULT 0,
    maintenance_days_since INT
);

-- 5. Defects Table (AI Predictions + Business Metadata)
CREATE TABLE defects (
    defect_id VARCHAR(50) PRIMARY KEY,
    production_id VARCHAR(50) REFERENCES production(production_id),
    defect_type VARCHAR(50) NOT NULL,
    confidence_score DECIMAL(5, 4) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    rework_units INT DEFAULT 0,
    scrap_units INT DEFAULT 0
);

-- 6. Quality Costs Table
CREATE TABLE quality_costs (
    production_id VARCHAR(50) PRIMARY KEY REFERENCES production(production_id),
    scrap_cost DECIMAL(12, 2) DEFAULT 0.00,
    rework_cost DECIMAL(12, 2) DEFAULT 0.00,
    downtime_cost DECIMAL(12, 2) DEFAULT 0.00,
    inspection_cost DECIMAL(12, 2) DEFAULT 0.00,
    total_quality_cost DECIMAL(12, 2) DEFAULT 0.00
);
