"""Relocatable paths within the handoff folder."""
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[2]
K1 = PROJECT / 'simulation/assets/source/robot'
SHOWROOM = PROJECT / 'simulation/assets/source/showroom/ikea_hands.xml'
AUDIT = PROJECT / 'artifacts/audit'
RUNTIME_ASSETS = PROJECT / 'artifacts/runtime'
DATASET = PROJECT / 'data/water_pouring_96'
SIM_PYTHON = PROJECT / 'run.sh'
