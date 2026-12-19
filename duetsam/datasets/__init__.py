from importlib import import_module


def call_load_dataset(cfg):
    name, load_type = cfg.dataset, cfg.load_type
    key = name.split("-")[0]

    if load_type == "load":
        function_name = "load_datasets"
    elif load_type == "soft":
        function_name = "load_datasets_soft"
    elif load_type == "visual":
        function_name = "load_datasets_visual"
    else:
        raise ValueError(f"Unsupported load type: {load_type}")

    if cfg.prompt == "coarse":
        function_name += "_coarse"

    module = import_module(f".{key}", package=__package__)
    return getattr(module, function_name)
