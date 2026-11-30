from sqlalchemy.orm import Mapped, mapped_column

from shoppilot.db.base import Base, Timestamps


class User(Timestamps, Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    vip_level: Mapped[str]
    default_address: Mapped[str | None]
