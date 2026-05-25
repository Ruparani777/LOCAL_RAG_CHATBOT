"""
Universal Database Connector
Supports: PostgreSQL, MySQL/MariaDB, SQLite, MSSQL
Uses SQLAlchemy under the hood.
"""

from sqlalchemy import (
    create_engine, text, inspect, MetaData,
    Table, select
)
from sqlalchemy.engine import Engine
from typing import Optional, Dict, List, Any, Tuple
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class DatabaseConnector:
    def __init__(self):
        self.engine: Optional[Engine] = None
        self.connection_string: Optional[str] = None
        self.db_type: Optional[str] = None
        self.metadata: Optional[MetaData] = None

    def connect(self, connection_string: str) -> Dict[str, Any]:
        """
        Connect to a database using a SQLAlchemy connection string.

        Supported formats:
          SQLite:     sqlite:///path/to/db.sqlite  OR  sqlite:///:memory:
          PostgreSQL: postgresql://user:pass@host:5432/dbname
          MySQL:      mysql+pymysql://user:pass@host:3306/dbname
          MSSQL:      mssql+pyodbc://user:pass@host/db?driver=...
        """
        try:
            self.engine = create_engine(
                connection_string,
                pool_pre_ping=True,
                connect_args={"connect_timeout": 10}
                if "postgresql" in connection_string or "mysql" in connection_string
                else {},
            )
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))

            self.connection_string = connection_string
            self.db_type = self._detect_db_type(connection_string)
            self.metadata = MetaData()
            self.metadata.reflect(bind=self.engine)

            logger.info(f"Connected to {self.db_type} database")
            return {
                "success": True,
                "db_type": self.db_type,
                "tables": self.get_table_names(),
            }
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return {"success": False, "error": str(e)}

    def _detect_db_type(self, conn_str: str) -> str:
        conn_str = conn_str.lower()
        if "postgresql" in conn_str or "postgres" in conn_str:
            return "postgresql"
        elif "mysql" in conn_str or "mariadb" in conn_str:
            return "mysql"
        elif "sqlite" in conn_str:
            return "sqlite"
        elif "mssql" in conn_str:
            return "mssql"
        elif "oracle" in conn_str:
            return "oracle"
        return "unknown"

    def is_connected(self) -> bool:
        if not self.engine:
            return False
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def get_table_names(self) -> List[str]:
        if not self.engine:
            return []
        inspector = inspect(self.engine)
        return inspector.get_table_names()

    def get_schema(self) -> Dict[str, Any]:
        """
        Returns full schema: tables, columns, types, primary keys, foreign keys.
        """
        if not self.engine:
            return {}

        inspector = inspect(self.engine)
        schema = {}

        for table_name in inspector.get_table_names():
            columns = []
            for col in inspector.get_columns(table_name):
                columns.append({
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": col.get("nullable", True),
                    "default": str(col.get("default", "")),
                })

            pk_info = inspector.get_pk_constraint(table_name)
            fk_info = inspector.get_foreign_keys(table_name)
            index_info = inspector.get_indexes(table_name)

            schema[table_name] = {
                "columns": columns,
                "primary_keys": pk_info.get("constrained_columns", []),
                "foreign_keys": [
                    {
                        "column": fk["constrained_columns"],
                        "references": f"{fk['referred_table']}.{fk['referred_columns']}",
                    }
                    for fk in fk_info
                ],
                "indexes": [idx["name"] for idx in index_info],
            }

        return schema

    def get_schema_as_text(self) -> str:
        """
        Returns schema in a format useful for LLM prompting (SQL CREATE TABLE style).
        """
        schema = self.get_schema()
        parts = []

        for table_name, info in schema.items():
            col_defs = []
            for col in info["columns"]:
                nullable = "" if col["nullable"] else " NOT NULL"
                pk = " PRIMARY KEY" if col["name"] in info["primary_keys"] else ""
                col_defs.append(f"  {col['name']} {col['type']}{nullable}{pk}")

            fk_defs = []
            for fk in info["foreign_keys"]:
                fk_defs.append(
                    f"  -- FK: {fk['column']} → {fk['references']}"
                )

            all_defs = col_defs + fk_defs
            parts.append(
                f"CREATE TABLE {table_name} (\n"
                + ",\n".join(all_defs)
                + "\n);"
            )

        return "\n\n".join(parts)

    def get_sample_data(
        self, table_name: str, limit: int = 10
    ) -> Tuple[List[str], List[List[Any]]]:
        """Returns (column_names, rows) for a table sample."""
        if not self.engine:
            return [], []
        try:
            with self.engine.connect() as conn:
                result = conn.execute(
                    text(f"SELECT * FROM {table_name} LIMIT {limit}")
                )
                columns = list(result.keys())
                rows = [list(row) for row in result.fetchall()]
            return columns, rows
        except Exception as e:
            logger.error(f"Sample data error for {table_name}: {e}")
            return [], []

    def execute_query(self, query: str) -> Dict[str, Any]:
        """
        Execute a SQL query and return results.
        Only SELECT queries are allowed for safety.
        """
        if not self.engine:
            return {"success": False, "error": "Not connected to any database"}

        # Safety check — only allow SELECT
        stripped = query.strip().upper()
        if not stripped.startswith("SELECT") and not stripped.startswith("WITH"):
            return {
                "success": False,
                "error": "Only SELECT queries are permitted for safety.",
            }

        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query))
                columns = list(result.keys())
                rows = [dict(zip(columns, row)) for row in result.fetchall()]

            return {
                "success": True,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
            }
        except Exception as e:
            logger.error(f"Query execution error: {e}")
            return {"success": False, "error": str(e)}

    def get_row_counts(self) -> Dict[str, int]:
        """Returns row count for every table."""
        counts = {}
        if not self.engine:
            return counts

        for table in self.get_table_names():
            try:
                with self.engine.connect() as conn:
                    result = conn.execute(
                        text(f"SELECT COUNT(*) FROM {table}")
                    )
                    counts[table] = result.scalar()
            except Exception:
                counts[table] = -1
        return counts

    def disconnect(self):
        if self.engine:
            self.engine.dispose()
            self.engine = None
            self.connection_string = None
            logger.info("Disconnected from database")


# Singleton instance
db_connector = DatabaseConnector()
