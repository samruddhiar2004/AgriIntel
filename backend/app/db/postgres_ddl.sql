-- AgriIntel PostgreSQL Operational Schema (Phase 8 / Azure PostgreSQL Ready)

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(64) UNIQUE NOT NULL,
    full_name VARCHAR(128) NOT NULL,
    role VARCHAR(32) NOT NULL CHECK (role IN ('admin', 'agronomist', 'analyst')),
    password_hash VARCHAR(256) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS agronomist_reviews (
    farmer_id VARCHAR(64) PRIMARY KEY,
    review_status VARCHAR(32) NOT NULL CHECK (
        review_status IN ('PENDING_REVIEW', 'APPROVED', 'MODIFIED', 'REJECTED', 'AUTO_ROUTINE')
    ),
    agronomist_notes TEXT,
    modified_action TEXT,
    reviewed_by VARCHAR(64),
    reviewed_at TIMESTAMP WITH TIME ZONE,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id SERIAL PRIMARY KEY,
    actor_username VARCHAR(64) NOT NULL,
    actor_role VARCHAR(32) NOT NULL,
    action VARCHAR(64) NOT NULL,
    target_resource VARCHAR(128),
    details TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
