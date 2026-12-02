# Data Retention and Privacy Policy

## Default Storage Retention Windows
Application logs and API audit trails are retained for 90 days in hot searchable storage and archived to cold object storage for an additional 275 days (365 days total). Metric time-series data is stored at 10-second granularity for 14 days, downsampled to 1-minute rollups for 90 days, and kept at 1-hour rollups for 2 years.

## Deletion Requests and Tombstones
When a tenant submits a GDPR or CCPA user erasure request via `DELETE /v2/privacy/subjects/{id}`, personally identifiable fields are purged from primary PostgreSQL tables within 24 hours. Search indexes and vector stores receive asynchronous tombstone markers and are compacted during the nightly index rebuild, completing full erasure within 72 hours. Immutable backup snapshots age out naturally on a 30-day rolling cycle.

## Encryption Standards
All data in transit requires TLS 1.2 or higher (TLS 1.3 preferred). Data at rest uses AES-256-GCM with envelope encryption managed via AWS KMS. Enterprise tenants can enable Customer-Managed Keys (CMK) to retain cryptographic revocation control over their primary storage buckets.
