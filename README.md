# EY Water Quality Challenge 2026

## Project Overview
Predicting water quality (Alkalinity, EC, DRP) in South Africa using satellite imagery.

## Data Architecture
Fusion of optical data (Landsat Collection 2) and climatic data (TerraClimate) to capture physical and seasonal variations.

## Feature Engineering
Creation of domain-specific indices (Concentration Index, Dilution Index) combining MNDWI, BSI, and Precipitation/PET.

## Modeling Strategy
Robust tree-based regressors (CatBoost) optimized for Out-Of-Distribution spatial prediction.

## Results
Achieved a purely predictive, non-leaked score of 0.2449 on the public leaderboard.
