"""Walk-forward fusion weight calibration and holdout backtests."""

__all__ = ["run_calibration", "run_holdout_fusion"]


def __getattr__(name: str):
    if name == "run_calibration":
        from backtest.calibrate import run_calibration as _run

        return _run
    if name == "run_holdout_fusion":
        from backtest.holdout import run_holdout_fusion as _run

        return _run
    raise AttributeError(name)
