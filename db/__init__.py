"""
Database layer for stockspred: store predictions and actual outcomes for comparison.
"""
from .schema import (
    get_connection,
    init_db,
    insert_prediction,
    update_actuals,
    get_predictions_with_actuals,
    get_all_predictions,
    get_runs_missing_actuals,
)
from .backfill import backfill_actuals
from .fusion_calibration import (
    ensure_fusion_weight_calibration_table,
    fetch_latest_optimal_weights,
    insert_fusion_weight_calibration,
)

__all__ = [
    "get_connection",
    "init_db",
    "insert_prediction",
    "update_actuals",
    "get_predictions_with_actuals",
    "get_all_predictions",
    "get_runs_missing_actuals",
    "backfill_actuals",
    "ensure_fusion_weight_calibration_table",
    "fetch_latest_optimal_weights",
    "insert_fusion_weight_calibration",
]
