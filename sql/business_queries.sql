-- ====================================================================
-- MANUFACTURING QUALITY ANALYTICS - BUSINESS SQL QUERIES
-- ====================================================================

-- 1. Overall Quality KPIs
SELECT 
    SUM(units_produced) AS total_units_produced,
    SUM(inspection_units) AS total_units_inspected,
    SUM(defective_units) AS total_defective_units,
    ROUND((SUM(defective_units)::NUMERIC / NULLIF(SUM(inspection_units), 0)) * 100, 2) AS overall_defect_rate_pct
FROM production;


-- 2. Defect Rate and Defect Count by Machine (Root-Cause Identification)
SELECT 
    m.machine_id,
    m.machine_name,
    COUNT(p.production_id) AS total_runs,
    SUM(p.units_produced) AS units_produced,
    SUM(p.defective_units) AS defective_units,
    ROUND((SUM(p.defective_units)::NUMERIC / NULLIF(SUM(p.inspection_units), 0)) * 100, 2) AS defect_rate_pct
FROM machines m
JOIN production p ON m.machine_id = p.machine_id
GROUP BY m.machine_id, m.machine_name
ORDER BY defect_rate_pct DESC;


-- 3. Defect Analysis by Shift
SELECT 
    p.shift,
    COUNT(p.production_id) AS production_runs,
    SUM(p.defective_units) AS defective_units,
    ROUND((SUM(p.defective_units)::NUMERIC / NULLIF(SUM(p.inspection_units), 0)) * 100, 2) AS shift_defect_rate_pct
FROM production p
GROUP BY p.shift
ORDER BY shift_defect_rate_pct DESC;


-- 4. Pareto Analysis: Total Quality Cost by Defect Type
SELECT 
    d.defect_type,
    COUNT(d.defect_id) AS defect_occurrences,
    SUM(d.scrap_units) AS total_scrap_units,
    SUM(d.rework_units) AS total_rework_units,
    SUM(qc.scrap_cost + qc.rework_cost) AS direct_defect_cost,
    ROUND(
        (SUM(qc.scrap_cost + qc.rework_cost) / SUM(SUM(qc.scrap_cost + qc.rework_cost)) OVER ()) * 100, 
        2
    ) AS cost_percentage
FROM defects d
JOIN quality_costs qc ON d.production_id = qc.production_id
GROUP BY d.defect_type
ORDER BY direct_defect_cost DESC;


-- 5. Total Cost of Quality (COQ) Breakdown
SELECT 
    SUM(scrap_cost) AS total_scrap_cost,
    SUM(rework_cost) AS total_rework_cost,
    SUM(downtime_cost) AS total_downtime_cost,
    SUM(inspection_cost) AS total_inspection_cost,
    SUM(total_quality_cost) AS grand_total_quality_cost
FROM quality_costs;


-- 6. Process Anomaly Correlation: Temperature vs. Crazing Defect Rate
SELECT 
    CASE 
        WHEN pm.temperature > 1200 THEN 'High (>1200C)'
        WHEN pm.temperature BETWEEN 900 AND 1200 THEN 'Normal (900-1200C)'
        ELSE 'Low (<900C)'
    END AS temp_range,
    COUNT(p.production_id) AS total_runs,
    COUNT(d.defect_id) AS crazing_defects_count
FROM process_measurements pm
JOIN production p ON pm.production_id = p.production_id
LEFT JOIN defects d ON p.production_id = d.production_id AND d.defect_type = 'Crazing'
GROUP BY temp_range
ORDER BY crazing_defects_count DESC;


-- 7. Cost Impact by Machine (For Management Investment / Maintenance Priority)
SELECT 
    m.machine_name,
    SUM(qc.scrap_cost) AS scrap_cost,
    SUM(qc.rework_cost) AS rework_cost,
    SUM(qc.downtime_cost) AS downtime_cost,
    SUM(qc.total_quality_cost) AS total_quality_loss
FROM machines m
JOIN production p ON m.machine_id = p.machine_id
JOIN quality_costs qc ON p.production_id = qc.production_id
GROUP BY m.machine_name
ORDER BY total_quality_loss DESC;
