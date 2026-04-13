-- ingestion/schema.sql
-- Full PostgreSQL schema for Medulla's Darshan log ingestion.
-- Matches the schema described in the paper for HPC I/O analysis.

-- Drop tables if they exist (for re-ingestion)
DROP TABLE IF EXISTS heatmap_records CASCADE;
DROP TABLE IF EXISTS mpiio_records CASCADE;
DROP TABLE IF EXISTS posix_records CASCADE;
DROP TABLE IF EXISTS stdio_records CASCADE;
DROP TABLE IF EXISTS lustre_records CASCADE;
DROP TABLE IF EXISTS header CASCADE;

-- Header table: one row per Darshan log
CREATE TABLE header (
    id              SERIAL PRIMARY KEY,
    log_path        TEXT UNIQUE NOT NULL,
    job_id          BIGINT,
    uid             INTEGER,
    start_time      BIGINT,         -- Unix timestamp
    end_time        BIGINT,         -- Unix timestamp
    runtime         DOUBLE PRECISION,
    nprocs          INTEGER,
    jobname         TEXT,
    exe             TEXT,
    metadata        JSONB,          -- Additional metadata from the log header
    ingested_at     TIMESTAMP DEFAULT NOW()
);

CREATE INDEX idx_header_log_path ON header(log_path);
CREATE INDEX idx_header_job_id ON header(job_id);

-- POSIX records table
CREATE TABLE posix_records (
    id              SERIAL PRIMARY KEY,
    header_id       INTEGER REFERENCES header(id) ON DELETE CASCADE,
    rank            INTEGER,
    file_name       TEXT,
    -- I/O counters
    posix_opens             BIGINT DEFAULT 0,
    posix_reads             BIGINT DEFAULT 0,
    posix_writes            BIGINT DEFAULT 0,
    posix_seeks             BIGINT DEFAULT 0,
    posix_stats             BIGINT DEFAULT 0,
    posix_mmaps             BIGINT DEFAULT 0,
    posix_fsyncs            BIGINT DEFAULT 0,
    posix_fdsyncs           BIGINT DEFAULT 0,
    posix_renames           BIGINT DEFAULT 0,
    -- Byte counts
    posix_bytes_read        BIGINT DEFAULT 0,
    posix_bytes_written     BIGINT DEFAULT 0,
    posix_max_byte_read     BIGINT DEFAULT 0,
    posix_max_byte_written  BIGINT DEFAULT 0,
    -- Access sizes (top 4)
    posix_access1_access    BIGINT DEFAULT 0,
    posix_access1_count     BIGINT DEFAULT 0,
    posix_access2_access    BIGINT DEFAULT 0,
    posix_access2_count     BIGINT DEFAULT 0,
    posix_access3_access    BIGINT DEFAULT 0,
    posix_access3_count     BIGINT DEFAULT 0,
    posix_access4_access    BIGINT DEFAULT 0,
    posix_access4_count     BIGINT DEFAULT 0,
    -- Sequentiality
    posix_seq_reads         BIGINT DEFAULT 0,
    posix_seq_writes        BIGINT DEFAULT 0,
    posix_consec_reads      BIGINT DEFAULT 0,
    posix_consec_writes     BIGINT DEFAULT 0,
    -- Alignment
    posix_file_alignment    BIGINT DEFAULT 0,
    posix_mem_alignment     BIGINT DEFAULT 0,
    posix_file_not_aligned  BIGINT DEFAULT 0,
    posix_mem_not_aligned   BIGINT DEFAULT 0,
    -- Timestamps
    posix_f_open_start_timestamp    DOUBLE PRECISION DEFAULT 0,
    posix_f_close_start_timestamp   DOUBLE PRECISION DEFAULT 0,
    posix_f_read_start_timestamp    DOUBLE PRECISION DEFAULT 0,
    posix_f_write_start_timestamp   DOUBLE PRECISION DEFAULT 0,
    posix_f_open_end_timestamp      DOUBLE PRECISION DEFAULT 0,
    posix_f_close_end_timestamp     DOUBLE PRECISION DEFAULT 0,
    posix_f_read_end_timestamp      DOUBLE PRECISION DEFAULT 0,
    posix_f_write_end_timestamp     DOUBLE PRECISION DEFAULT 0,
    -- Cumulative time
    posix_f_read_time       DOUBLE PRECISION DEFAULT 0,
    posix_f_write_time      DOUBLE PRECISION DEFAULT 0,
    posix_f_meta_time       DOUBLE PRECISION DEFAULT 0,
    -- Rank performance
    posix_fastest_rank      INTEGER DEFAULT 0,
    posix_fastest_rank_bytes BIGINT DEFAULT 0,
    posix_slowest_rank      INTEGER DEFAULT 0,
    posix_slowest_rank_bytes BIGINT DEFAULT 0,
    posix_f_variance_rank_time  DOUBLE PRECISION DEFAULT 0,
    posix_f_variance_rank_bytes DOUBLE PRECISION DEFAULT 0,
    -- Size bucket distributions (stored as JSONB for flexibility)
    posix_size_read_buckets     JSONB,
    posix_size_write_buckets    JSONB,
    -- Stride info
    posix_stride1_stride    BIGINT DEFAULT 0,
    posix_stride1_count     BIGINT DEFAULT 0,
    posix_stride2_stride    BIGINT DEFAULT 0,
    posix_stride2_count     BIGINT DEFAULT 0,
    posix_stride3_stride    BIGINT DEFAULT 0,
    posix_stride3_count     BIGINT DEFAULT 0,
    posix_stride4_stride    BIGINT DEFAULT 0,
    posix_stride4_count     BIGINT DEFAULT 0
);

CREATE INDEX idx_posix_header ON posix_records(header_id);
CREATE INDEX idx_posix_rank ON posix_records(rank);

-- MPIIO records table
CREATE TABLE mpiio_records (
    id              SERIAL PRIMARY KEY,
    header_id       INTEGER REFERENCES header(id) ON DELETE CASCADE,
    rank            INTEGER,
    file_name       TEXT,
    -- I/O counters
    mpiio_indep_reads       BIGINT DEFAULT 0,
    mpiio_indep_writes      BIGINT DEFAULT 0,
    mpiio_coll_reads        BIGINT DEFAULT 0,
    mpiio_coll_writes       BIGINT DEFAULT 0,
    mpiio_nb_reads          BIGINT DEFAULT 0,
    mpiio_nb_writes         BIGINT DEFAULT 0,
    mpiio_split_reads       BIGINT DEFAULT 0,
    mpiio_split_writes      BIGINT DEFAULT 0,
    -- Byte counts
    mpiio_bytes_read        BIGINT DEFAULT 0,
    mpiio_bytes_written     BIGINT DEFAULT 0,
    -- Access sizes (top 4)
    mpiio_access1_access    BIGINT DEFAULT 0,
    mpiio_access1_count     BIGINT DEFAULT 0,
    mpiio_access2_access    BIGINT DEFAULT 0,
    mpiio_access2_count     BIGINT DEFAULT 0,
    mpiio_access3_access    BIGINT DEFAULT 0,
    mpiio_access3_count     BIGINT DEFAULT 0,
    mpiio_access4_access    BIGINT DEFAULT 0,
    mpiio_access4_count     BIGINT DEFAULT 0,
    -- Other operations
    mpiio_indep_opens       BIGINT DEFAULT 0,
    mpiio_coll_opens        BIGINT DEFAULT 0,
    mpiio_syncs             BIGINT DEFAULT 0,
    mpiio_hints             BIGINT DEFAULT 0,
    mpiio_views             BIGINT DEFAULT 0,
    -- Timestamps
    mpiio_f_open_start_timestamp    DOUBLE PRECISION DEFAULT 0,
    mpiio_f_close_start_timestamp   DOUBLE PRECISION DEFAULT 0,
    mpiio_f_read_start_timestamp    DOUBLE PRECISION DEFAULT 0,
    mpiio_f_write_start_timestamp   DOUBLE PRECISION DEFAULT 0,
    mpiio_f_open_end_timestamp      DOUBLE PRECISION DEFAULT 0,
    mpiio_f_close_end_timestamp     DOUBLE PRECISION DEFAULT 0,
    mpiio_f_read_end_timestamp      DOUBLE PRECISION DEFAULT 0,
    mpiio_f_write_end_timestamp     DOUBLE PRECISION DEFAULT 0,
    -- Cumulative time
    mpiio_f_read_time       DOUBLE PRECISION DEFAULT 0,
    mpiio_f_write_time      DOUBLE PRECISION DEFAULT 0,
    mpiio_f_meta_time       DOUBLE PRECISION DEFAULT 0,
    -- Rank performance
    mpiio_fastest_rank      INTEGER DEFAULT 0,
    mpiio_fastest_rank_bytes BIGINT DEFAULT 0,
    mpiio_slowest_rank      INTEGER DEFAULT 0,
    mpiio_slowest_rank_bytes BIGINT DEFAULT 0,
    mpiio_f_variance_rank_time  DOUBLE PRECISION DEFAULT 0,
    mpiio_f_variance_rank_bytes DOUBLE PRECISION DEFAULT 0,
    -- Size bucket distributions
    mpiio_size_read_buckets     JSONB,
    mpiio_size_write_buckets    JSONB
);

CREATE INDEX idx_mpiio_header ON mpiio_records(header_id);
CREATE INDEX idx_mpiio_rank ON mpiio_records(rank);

-- STDIO records table
CREATE TABLE stdio_records (
    id              SERIAL PRIMARY KEY,
    header_id       INTEGER REFERENCES header(id) ON DELETE CASCADE,
    rank            INTEGER,
    file_name       TEXT,
    -- I/O counters
    stdio_opens             BIGINT DEFAULT 0,
    stdio_reads             BIGINT DEFAULT 0,
    stdio_writes            BIGINT DEFAULT 0,
    stdio_seeks             BIGINT DEFAULT 0,
    stdio_flushes           BIGINT DEFAULT 0,
    -- Byte counts
    stdio_bytes_read        BIGINT DEFAULT 0,
    stdio_bytes_written     BIGINT DEFAULT 0,
    stdio_max_byte_read     BIGINT DEFAULT 0,
    stdio_max_byte_written  BIGINT DEFAULT 0,
    -- Timestamps
    stdio_f_open_start_timestamp    DOUBLE PRECISION DEFAULT 0,
    stdio_f_close_start_timestamp   DOUBLE PRECISION DEFAULT 0,
    stdio_f_read_start_timestamp    DOUBLE PRECISION DEFAULT 0,
    stdio_f_write_start_timestamp   DOUBLE PRECISION DEFAULT 0,
    stdio_f_open_end_timestamp      DOUBLE PRECISION DEFAULT 0,
    stdio_f_close_end_timestamp     DOUBLE PRECISION DEFAULT 0,
    stdio_f_read_end_timestamp      DOUBLE PRECISION DEFAULT 0,
    stdio_f_write_end_timestamp     DOUBLE PRECISION DEFAULT 0,
    -- Cumulative time
    stdio_f_read_time       DOUBLE PRECISION DEFAULT 0,
    stdio_f_write_time      DOUBLE PRECISION DEFAULT 0,
    stdio_f_meta_time       DOUBLE PRECISION DEFAULT 0,
    -- Rank performance
    stdio_fastest_rank      INTEGER DEFAULT 0,
    stdio_fastest_rank_bytes BIGINT DEFAULT 0,
    stdio_slowest_rank      INTEGER DEFAULT 0,
    stdio_slowest_rank_bytes BIGINT DEFAULT 0,
    stdio_f_variance_rank_time  DOUBLE PRECISION DEFAULT 0,
    stdio_f_variance_rank_bytes DOUBLE PRECISION DEFAULT 0
);

CREATE INDEX idx_stdio_header ON stdio_records(header_id);
CREATE INDEX idx_stdio_rank ON stdio_records(rank);

-- Lustre records table (striping information)
CREATE TABLE lustre_records (
    id              SERIAL PRIMARY KEY,
    header_id       INTEGER REFERENCES header(id) ON DELETE CASCADE,
    file_name       TEXT,
    -- Lustre-specific
    lustre_stripe_size      BIGINT DEFAULT 0,
    lustre_stripe_count     INTEGER DEFAULT 0,
    lustre_ost_count        INTEGER DEFAULT 0,
    lustre_mdt_count        INTEGER DEFAULT 0,
    lustre_osts_used        JSONB           -- List of OST indices used
);

CREATE INDEX idx_lustre_header ON lustre_records(header_id);

-- Heatmap records table (optional, for temporal access patterns)
CREATE TABLE heatmap_records (
    id              SERIAL PRIMARY KEY,
    header_id       INTEGER REFERENCES header(id) ON DELETE CASCADE,
    rank            INTEGER,
    file_name       TEXT,
    module          TEXT,           -- e.g. 'POSIX', 'MPIIO'
    bin_start       DOUBLE PRECISION,
    bin_end         DOUBLE PRECISION,
    read_count      BIGINT DEFAULT 0,
    write_count     BIGINT DEFAULT 0
);

CREATE INDEX idx_heatmap_header ON heatmap_records(header_id);
CREATE INDEX idx_heatmap_rank ON heatmap_records(rank);
