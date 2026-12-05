"""Canonical column schema, PII classifications, and feature-group registry."""

from __future__ import annotations

# Columns verified 100% empty in Phase 0 audit
EMPTY_COLUMNS: tuple[str, ...] = (
    "Initial Year Yield (Previous Year Yield)",
    "Final Year Yield (Current Year Yield)",
    "Electrical_Conductivity_dS_m",
    "Organic_Carbon_Percent",
)

# Columns verified constant (zero variance) in Phase 0 audit
CONSTANT_COLUMNS: tuple[str, ...] = (
    "Crop",
    "Crop_Variety",
    "Target_Yield_MT_Acre",
    "Harvest_Date",
    "Soil_Type",
    "Irrigation_Method",
    "Drip_Efficiency",
    "Emitter_Count",
    "Emitter_Spacing_m",
    "Drip_Flow_Rate_LPH",
    "Lateral_Spacing_m",
    "Available_Sodium_meq_100g",
    "Free_Lime_CaCO3_Percent",
    "Iron_ppm",
    "Manganese_ppm",
    "Zinc_ppm",
    "Copper_ppm",
    "Sulphur_ppm",
    "Boron_ppm",
)

# Sensitive PII columns excluded from analytical/ML tables
PII_COLUMNS: tuple[str, ...] = (
    "Farmer_Name",
    "Mobile_Number",
    "Latitude",
    "Longitude",
)

# Weather & microclimate numeric columns
WEATHER_NUMERIC_COLUMNS: tuple[str, ...] = (
    "T_min",
    "T_max",
    "H_min",
    "H_max",
    "P_min",
    "P_max",
    "WS_min",
    "WS_max",
    "LW_min",
    "LW_max",
    "Lux_min",
    "Lux_max",
    "Si_min",
    "Si_max",
    "Rainfall_mm",
    "Wind_direction",
    "VPD",
    "GDD",
    "ET",
)

# IoT soil sensor numeric columns
SOIL_SENSOR_COLUMNS: tuple[str, ...] = (
    "ST_min",
    "ST_max",
    "SM_min1",
    "SM_max1",
    "SM_min2",
    "SM_max2",
)

# Active (non-constant, non-empty) lab soil columns
SOIL_LAB_ACTIVE_COLUMNS: tuple[str, ...] = (
    "Soil_pH",
    "Available_Nitrogen_kg_ha",
    "Available_Phosphorus_kg_ha",
    "Available_Potassium_kg_ha",
)

# Satellite vegetation indices
VEGETATION_INDEX_COLUMNS: tuple[str, ...] = (
    "NDVI",
    "EVI",
    "NDWI",
    "RECI",
    "NDRE",
    "NDMI",
    "LSWI",
    "SAVI",
    "MSI",
    "TGI",
    "CIG",
)

# Fertilizer & nutrient input numeric columns
NUTRIENT_INPUT_COLUMNS: tuple[str, ...] = (
    "N",
    "P",
    "K",
    "S",
    "Ca",
    "Mg",
    "Fe",
)

# Crop growth stage normalization mapping
GROWTH_STAGE_CANONICAL_MAP: dict[str, str] = {
    "Germination": "Germination",
    "Germination & Emergence": "Germination",
    "Tillering": "Tillering",
    "Tillering & Formative": "Tillering",
    "Grand Growth": "Grand Growth",
    "Grand Growth & Elongation": "Grand Growth",
    "Ripening & Maturity": "Ripening & Maturity",
}

# Non-sugarcane pest alert prefixes discovered in Phase 0 audit (24 rows)
NON_SUGARCANE_PEST_PREFIXES: tuple[str, ...] = (
    "GUAVA_",
    "PEST_GUAVA_",
    "POMEGRANATE_",
    "PEST_POMEGRANATE_",
    "PEST_BANANA_",
)

WEATHER_STATION_NAMES: frozenset[str] = frozenset({"Satki - Hub Ws"})
