from types import SimpleNamespace


def dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    elif isinstance(d, list):
        return [dict_to_namespace(v) for v in d]
    return d


def var_dir(cfg):
    """<output_dir>/<target variable(s)>, e.g. experiments/step1b_unet/temp; fold runs go below it."""
    return f'{cfg["output_dir"]}/{"_".join(cfg["data"]["target_vars"])}'


def apply_fold(cfg, fold_name):
    """Set split.train/split.val from split.folds[fold_name] and put outputs in <output_dir>/<var>/<fold_name>.

    The configs only define split.test, split.folds and split.full, so train/val years always come
    from a fold. fold_name "full" trains on split.full.train with no val years (final model).

    Works on the raw config dict (before dict_to_namespace); used by train.py and evaluate.py so
    both resolve a fold, and so its run directory, the same way.

    A fold may also split days within the years: val_days_of_month (e.g. [1, 2, 3, 4, 5]) are the validation days,
    and training drops them plus gap_days calendar days on each side (consecutive days are correlated).
    """
    fold = {}
    if fold_name == "full":
        train, val = cfg["split"]["full"]["train"], []
    else:
        fold = cfg["split"]["folds"][fold_name]     # KeyError = unknown fold name
        train, val = fold["train"], fold["val"]
    cfg["split"]["train"] = {"years": train}
    cfg["split"]["val"] = {"years": val}
    cfg["split"]["val_days_of_month"] = fold.get("val_days_of_month")
    cfg["split"]["gap_days"] = fold.get("gap_days", 0)
    cfg["output_dir"] = f"{var_dir(cfg)}/{fold_name}"
    return cfg
