"""Shared utilities: config handling, seeding, environment, logging."""

from .config import (  # noqa: F401
    PROJECT_ROOT,
    apply_overrides,
    deep_merge,
    dump_yaml,
    flatten,
    get,
    load_experiment_config,
    load_yaml,
    resolve_path,
    set_default,
    set_in,
)
from .backup import (  # noqa: F401
    backup_run,
    backup_summary,
    copy_aggregate,
    verify_json_files,
)
from .env import (  # noqa: F401
    autocast_context,
    drive_mounted,
    environment_info,
    is_colab,
    is_persistent_path,
    get_rng_state,
    make_grad_scaler,
    persistence_warning,
    read_json,
    resolve_amp,
    resolve_device,
    seed_everything,
    set_rng_state,
    write_json,
)
from .logging import NullLogger, RunLogger  # noqa: F401
