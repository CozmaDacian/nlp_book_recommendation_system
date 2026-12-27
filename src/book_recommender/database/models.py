from sqlalchemy import BigInteger, ForeignKey, Identity, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Work(Base):
    __tablename__ = "works"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    title: Mapped[str] = mapped_column(Text)

    editions: Mapped[list["Edition"]] = relationship(back_populates="work")


class Edition(Base):
    __tablename__ = "editions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    work_id: Mapped[int] = mapped_column(ForeignKey("works.id"), index=True)
    title: Mapped[str] = mapped_column(Text)
    language_code: Mapped[str | None] = mapped_column(String(35))
    isbn: Mapped[str | None] = mapped_column(String(13), index=True)

    work: Mapped[Work] = relationship(back_populates="editions")


class WorkSourceIdentifier(Base):
    __tablename__ = "work_source_identifiers"
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_work_source_external_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    work_id: Mapped[int] = mapped_column(ForeignKey("works.id"), index=True)
    source: Mapped[str] = mapped_column(Text)
    external_id: Mapped[str] = mapped_column(Text)


class EditionSourceIdentifier(Base):
    __tablename__ = "edition_source_identifiers"
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_edition_source_external_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    edition_id: Mapped[int] = mapped_column(ForeignKey("editions.id"), index=True)
    source: Mapped[str] = mapped_column(Text)
    external_id: Mapped[str] = mapped_column(Text)
