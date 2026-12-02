from pathlib import Path
from threading import Lock

from alembic.config import Config

from alembic import command

# Alembic installs process-global context proxies, even for separate database files.
_upgrade_lock = Lock()


def migration_config(db_url: str) -> Config:
    package_dir = Path(__file__).resolve().parent
    scripts = package_dir / "alembic"
    if not scripts.is_dir():
        # Editable installs keep the Alembic CLI environment at the project root.
        scripts = package_dir.parents[2] / "alembic"
    config = Config()
    config.set_main_option("script_location", str(scripts).replace("%", "%%"))
    config.attributes["db_url"] = db_url
    return config


def upgrade_head(db_url: str) -> None:
    with _upgrade_lock:
        command.upgrade(migration_config(db_url), "head")
