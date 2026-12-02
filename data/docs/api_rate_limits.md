# API Rate Limits and Quotas

## Token Bucket Tiers
All public REST endpoints enforce a distributed Redis-backed token bucket per workspace and API key. Starter plans receive 120 requests per minute with a burst capacity of 30 requests. Growth plans receive 1,200 requests per minute with a burst of 200 requests. Enterprise plans receive 10,000 requests per minute by default and support custom ceiling agreements.

## Rate-Limit Response Headers
Every API response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` (UTC epoch seconds). When a client exhausts its bucket, the gateway returns HTTP `429 Too Many Requests` along with a `Retry-After` header indicating how many seconds to wait before retrying. Clients should apply exponential backoff with full jitter rather than fixed-interval polling.

## Batch Endpoints and Ingestion Caps
Bulk ingestion endpoints (`/v2/events/batch`) accept up to 500 records per request or 2 MB compressed payload size, whichever limit is reached first. Concurrent open WebSocket streams are capped at 25 per Starter workspace, 250 per Growth workspace, and 2,500 per Enterprise workspace.
