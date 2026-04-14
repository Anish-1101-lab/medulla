short_descriptions = {
    "lustre": """
table name LUSTRE:
 - Only contains info about over which OST's each file was striped
 - Does NOT contain any byte counts or operation counts
 - Also contains global information about number of OST's and MDT's
""",

    "stdio": """
table name STDIO:
- Less informative than the other tables
- Gross I/O size, read/write operation counts, approximate file size
- Metadata operation counts (opens, seeks)
- Cumulative time in reads, writes, and metadata
- Rank performance and variability (fastest/slowest ranks, bytes, times, variance)
""",

    "posix": """
table name POSIX:
- Gross I/O size, read/write operation counts, approximate file size
- 4 most common access sizes and their frequencies
- Access patterns (consecutive, sequential)
- 4 most common strides between successive operations
- Metadata operation counts (opens, stats, seeks, renames, syncs, mmaps)
- File and memory alignment, unaligned operations
- Operation start/end timestamps (open, read, write, close)
- Cumulative time spent in reads, writes, and metadata
- Rank performance and variability (fastest/slowest ranks, bytes, times, variance)
- Slowest operation durations and their sizes
- Data volume distribution by read/write size buckets
""",

    "mpiio": """
table name MPIIO:
 - I/O counts & sizes: independent, collective, non-blocking, and split reads/writes; total bytes read/written; 4 most common access sizes with counts; bucketed I/O sizes for reads and writes
 - Other operations counts: independent/collective opens, syncs, hints, views
 - Cumulative time spent in reads, writes, and metadata
 - Operation start/end timestamps (open, read, write, close)
 - Rank performance and variability (fastest/slowest ranks, bytes, times, variance, slowest operation durations and their sizes)
 - Data volume distribution by read/write size buckets

 Remember MPIIO data indirectly becomes POSIX data, so an application using only MPIIO will have records and I/O in both MPIIO and POSIX tables.
""",
}


def get_schema(name: str):
    print(f"Schema gotten: {name}")

    descriptions = {
        "lustre": """
There was an error accessing this schema!
""",
        "stdio": """
There was an error accessing this schema!
""",
        "posix": """
There was an error accessing this schema!
""",
        "mpiio": """
There was an error accessing this schema!
""",
    }
    with open("datasource-descriptions/posix_cols.txt", 'r') as posix_file:
        descriptions['posix'] = posix_file.read()
    with open("datasource-descriptions/mpiio_cols.txt", 'r') as mpiio_file:
        descriptions['mpiio'] = mpiio_file.read()
    with open("datasource-descriptions/stdio_cols.txt", 'r') as stdio_file:
        descriptions['stdio'] = stdio_file.read()
    with open("datasource-descriptions/lustre_cols.txt", 'r') as lustre_file:
        descriptions['lustre'] = lustre_file.read()

    return descriptions[name.lower()]

def list_tables():
    import nerves
    engine = nerves.get_engine()
    if engine and engine.name == 'sqlite':
        query = "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
    else:
        query = "SELECT tablename as name FROM pg_tables WHERE schemaname = 'public';"
    
    res = nerves.sql_query(query)
    if isinstance(res, str) or 'output' not in res:
        # If there's an error or no output, return empty string or handle gracefully
        return "Error listing tables: " + str(res)
        
    tables = res['output']
    print(f"Tables found: {tables}")

    table_names = [row["name"] for row in tables]
    # Filter and join descriptions
    desc_list = []
    for n in table_names:
        name_lower = n.lower()
        if name_lower in short_descriptions:
            desc_list.append(short_descriptions[name_lower])
            
    return '\n\n'.join(desc_list)
