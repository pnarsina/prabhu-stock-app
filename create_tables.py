"""
Create all tables required in the stockpred database.
Run from next-gen folder: python create_tables.py
"""
import sys
from pathlib import Path

# Ensure next-gen is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from db import init_db

if __name__ == "__main__":
    try:
        init_db()
        print("Tables created successfully: prediction_runs, stock_history")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
