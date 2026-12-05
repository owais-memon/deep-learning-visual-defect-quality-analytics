import os
import sys
import argparse
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "business")
SQL_DIR = os.path.join(PROJECT_ROOT, "sql")

def parse_args():
    parser = argparse.ArgumentParser(description="PostgreSQL Database Ingestion & Analytical Queries Setup")
    parser.add_argument("--host", type=str, default=os.getenv("POSTGRES_HOST", "localhost"), help="PostgreSQL host")
    parser.add_argument("--port", type=int, default=int(os.getenv("POSTGRES_PORT", 5432)), help="PostgreSQL port")
    parser.add_argument("--user", type=str, default=os.getenv("POSTGRES_USER", "postgres"), help="PostgreSQL username")
    parser.add_argument("--password", type=str, default=os.getenv("POSTGRES_PASSWORD", "postgres"), help="PostgreSQL password")
    parser.add_argument("--dbname", type=str, default=os.getenv("POSTGRES_DB", "manufacturing_db"), help="Target database name")
    parser.add_argument("--run-queries", action="store_true", help="Execute analytical SQL queries after ingestion")
    return parser.parse_args()

def create_database_if_not_exists(host, port, user, password, dbname):
    """Connects to default 'postgres' database and creates target database if it doesn't exist."""
    print(f"Connecting to PostgreSQL server at {host}:{port}...")
    default_url = URL.create(
        drivername="postgresql+psycopg2",
        username=user,
        password=password,
        host=host,
        port=port,
        database="postgres"
    )
    engine = create_engine(default_url, isolation_level="AUTOCOMMIT")

    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT 1 FROM pg_database WHERE datname = '{dbname}'"))
        exists = result.scalar()
        if not exists:
            print(f"Database '{dbname}' does not exist. Creating database...")
            conn.execute(text(f"CREATE DATABASE {dbname}"))
            print(f"Database '{dbname}' created successfully!")
        else:
            print(f"Database '{dbname}' already exists.")

def get_target_engine(host, port, user, password, dbname):
    target_url = URL.create(
        drivername="postgresql+psycopg2",
        username=user,
        password=password,
        host=host,
        port=port,
        database=dbname
    )
    return create_engine(target_url)

def apply_schema(engine):
    schema_file = os.path.join(SQL_DIR, "schema.sql")
    if not os.path.exists(schema_file):
        raise FileNotFoundError(f"Schema file not found at {schema_file}")

    print("Applying DDL database schema from sql/schema.sql...")
    with open(schema_file, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    with engine.begin() as conn:
        conn.execute(text(schema_sql))
    print("Schema applied successfully!")

def ingest_csv_data(engine):
    tables = [
        ("machines", "machines.csv"),
        ("products", "products.csv"),
        ("production", "production.csv"),
        ("process_measurements", "process_measurements.csv"),
        ("defects", "defects.csv"),
        ("quality_costs", "quality_costs.csv")
    ]

    print("\nIngesting synthetic CSV data into PostgreSQL tables...")
    for table_name, csv_filename in tables:
        csv_path = os.path.join(DATA_DIR, csv_filename)
        if not os.path.exists(csv_path):
            print(f"Warning: File {csv_filename} missing in {DATA_DIR}. Skipping.")
            continue

        df = pd.read_csv(csv_path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

        df.to_sql(name=table_name, con=engine, if_exists="append", index=False)
        print(f"  [+] Ingested {len(df):>5} rows into '{table_name}' table.")

def run_analytical_queries(engine):
    queries_file = os.path.join(SQL_DIR, "business_queries.sql")
    if not os.path.exists(queries_file):
        print(f"Queries file not found at {queries_file}")
        return

    print("\n==================================================")
    print("      RUNNING MANUFACTURING BUSINESS SQL QUERIES")
    print("==================================================")

    with open(queries_file, "r", encoding="utf-8") as f:
        sql_content = f.read()

    # Split queries by semicolon
    raw_queries = [q.strip() for q in sql_content.split(";") if q.strip()]

    with engine.connect() as conn:
        for idx, query in enumerate(raw_queries, 1):
            if not query or query.startswith("-- =="):
                continue
            first_line = query.split("\n")[0]
            print(f"\n--- Query #{idx}: {first_line} ---")
            df = pd.read_sql(text(query), conn)
            print(df.to_string(index=False))

def main():
    args = parse_args()
    try:
        create_database_if_not_exists(args.host, args.port, args.user, args.password, args.dbname)
        engine = get_target_engine(args.host, args.port, args.user, args.password, args.dbname)
        apply_schema(engine)
        ingest_csv_data(engine)

        if args.run_queries:
            run_analytical_queries(engine)

        print("\nPostgreSQL Database setup & ingestion complete!")

    except Exception as e:
        print(f"\nDatabase setup error: {e}", file=sys.stderr)
        print("Tip: Check if PostgreSQL service is running and credentials are correct.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
