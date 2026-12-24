from sqlalchemy import event
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase

from arena_authoring.config import settings

DATABASE_URL = f"sqlite+aiosqlite:///{settings.data_dir / 'arena.db'}"

# WAL plus a generous busy timeout on EVERY connection: batch workers,
# supervisors, and the web service write concurrently, and the default
# rollback-journal SQLite locks whole-database instantly, which crashed
# parallel batch preparation with "database is locked" and orphaned every
# in-flight target. Pool-level events are the only place that reaches each
# new pooled DBAPI connection, so the pragmas live here rather than init_db.
engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    connect_args={"timeout": 60, "check_same_thread": False},
    poolclass=NullPool,
)


@event.listens_for(engine.sync_engine, "connect")
def _sqlite_pragmas(dbapi_connection, _record):  # noqa: ANN001 - SQLAlchemy hook signature
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=60000")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        def _create_missing_indexes(sync_conn):
            # create_all does not add indexes to tables created by earlier versions.
            for table in Base.metadata.sorted_tables:
                for index in table.indexes:
                    index.create(sync_conn, checkfirst=True)

        await conn.run_sync(_create_missing_indexes)


class Base(DeclarativeBase):
    pass


async def get_db():
    async with async_session() as session:
        yield session
