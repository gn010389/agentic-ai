import os
import csv
import psycopg2
from psycopg2 import extras
from datetime import datetime

DATABASE_URL = "postgresql://postgres:postgres@localhost:5432/agentaidb"
CSV_FILE = "nifty500_close_2y.csv"

def main():
    print("Connecting to database...")
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()
    
    print("Reading CSV headers...")
    with open(CSV_FILE, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        tickers = headers[1:]
        
    print(f"Detected {len(tickers)} ticker columns.")
    
    # Drop existing table if any to avoid schema conflicts
    print("Dropping old stock_prices table if it exists...")
    cur.execute("DROP TABLE IF EXISTS stock_prices;")
    conn.commit()
    
    # Create table with all ticker columns
    print("Creating table stock_prices with 501 columns...")
    columns_def = ['date DATE PRIMARY KEY']
    for ticker in tickers:
        # Quote column names to handle special characters (e.g. dots, numbers)
        columns_def.append(f'"{ticker}" NUMERIC')
        
    create_table_sql = f"CREATE TABLE stock_prices ({', '.join(columns_def)});"
    cur.execute(create_table_sql)
    conn.commit()
    
    print("Parsing CSV rows...")
    data_to_insert = []
    with open(CSV_FILE, 'r') as f:
        reader = csv.reader(f)
        next(reader) # skip header
        
        for row in reader:
            if not row:
                continue
            date_str = row[0]
            try:
                date_val = datetime.strptime(date_str, '%m/%d/%Y').date()
            except ValueError:
                try:
                    date_val = datetime.strptime(date_str, '%Y-%m-%d').date()
                except ValueError:
                    print(f"Skipping row with invalid date: {date_str}")
                    continue
            
            row_data = [date_val]
            # Handle empty values
            for val in row[1:]:
                val_stripped = val.strip()
                if val_stripped == '':
                    row_data.append(None)
                else:
                    try:
                        row_data.append(float(val_stripped))
                    except ValueError:
                        row_data.append(None)
            
            # If the row is shorter than headers, pad with None
            while len(row_data) < len(headers):
                row_data.append(None)
            # If the row is longer, truncate it to match headers
            if len(row_data) > len(headers):
                row_data = row_data[:len(headers)]
                
            data_to_insert.append(tuple(row_data))
            
    print(f"Total rows to insert: {len(data_to_insert)}")
    
    # Construct INSERT ... ON CONFLICT query
    col_names = ['date'] + [f'"{t}"' for t in tickers]
    columns_str = ", ".join(col_names)
    placeholders_str = ", ".join(["%s"] * len(col_names))
    
    update_sets = [f'"{t}" = EXCLUDED."{t}"' for t in tickers]
    update_str = ", ".join(update_sets)
    
    insert_query = f"INSERT INTO stock_prices ({columns_str}) VALUES %s ON CONFLICT (date) DO UPDATE SET {update_str}"
    
    # Batch insert (batch size is kept to 100 to avoid PostgreSQL parameter count limit of 65535)
    print("Inserting data in batches...")
    batch_size = 100
    for i in range(0, len(data_to_insert), batch_size):
        batch = data_to_insert[i:i+batch_size]
        extras.execute_values(cur, insert_query, batch)
        conn.commit()
        print(f"Inserted batch {i // batch_size + 1}/{(len(data_to_insert) - 1) // batch_size + 1}")
        
    cur.close()
    conn.close()
    print("Data loading completed successfully!")

if __name__ == "__main__":
    main()
