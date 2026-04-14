from dotenv import load_dotenv
import os

def get_db_path():
    load_dotenv()
    return os.getenv("DB_PATH")

from sqlalchemy import create_engine, text
import yaml

_db_path = get_db_path()

def _create_engine_for_path(db_path):
    """Create a SQLAlchemy engine with appropriate settings for the given DB path."""
    if db_path.startswith("postgresql://") or db_path.startswith("postgres://"):
        return create_engine(db_path, echo=True, future=True,
                             connect_args={"options": "-c statement_timeout=30000"})
    else:
        return create_engine(db_path, echo=True, future=True)

engine = _create_engine_for_path(_db_path)

def reinit_engine(db_path: str):
    """Reinitialize the global SQLAlchemy engine to point to a new database.
    Used by the TraceBench runner to switch between trace databases."""
    global engine, _db_path
    _db_path = db_path
    os.environ["DB_PATH"] = db_path
    engine = _create_engine_for_path(db_path)

def get_engine():
    """Accessor for the global SQLAlchemy engine."""
    return engine

def sql_query(query: str):
    try:
        with engine.connect() as conn:
            result_proxy = conn.execute(text(query))
            rows = result_proxy.fetchall()
            result = [dict(row._mapping) for row in rows]  # Convert to dict

    except Exception as e: #change to sql alchemy error
        print(f"SQL: Error: {e}")
        return {"error": f"Error running your query with SQLAlchemy: {e}"}

    if len(result) < 100:
        result = [fix_decimal_type(r) for r in result]

    print(f"SQL: result:")
    print(f"This is result = {result}")

    if len(yaml.dump(result)) > 2000:
        print("result too long")
        return {"error": f"Error: Query result longer than 2000 characters. (It returned {len(result)} rows and {len(result[0]) if len(result) != 0 else 0} columns). Please reframe your query."}
    else:
        return {"output": result}

from descriptions import get_schema

def get_schema_text(name: str) -> str:
    """Wrapper for get_schema that returns a string (for OpenAI tool dispatch)."""
    return get_schema(name)

agent_tools = [sql_query, get_schema]



#------------ HELPERS ------------
from decimal import Decimal
def fix_decimal_type(d):
    """
    Convert Decimal values in a dict:
    - to int if they are whole numbers
    - to float if they have a fractional part
    Leaves other types unchanged.
    """
    fixed = {}
    for k, v in d.items():
        if isinstance(v, Decimal):
            if v == v.to_integral_value():
                fixed[k] = int(v)
            else:
                fixed[k] = float(v)
        else:
            fixed[k] = v
    return fixed
