# Deployment and Rollback Procedures

## Canary Rollout Stages
Production deployments progress through three automated canary stages in Kubernetes: 5% traffic for 10 minutes, 25% traffic for 15 minutes, and 100% full rollout. Prometheus alert rules monitor HTTP 5xx error rates and p99 request latency throughout each stage. If 5xx errors exceed 0.5% or p99 latency increases by more than 40% over baseline, Argo Rollouts aborts promotion automatically.

## Database Schema Migrations
All PostgreSQL migrations must follow expand-and-contract patterns so application pods from version N and version N+1 can run concurrently during canary rollouts. Destructive operations (`DROP COLUMN`, `DROP TABLE`, or blocking `ALTER TABLE` locks) are prohibited in the same release that removes application code references.

## Manual Emergency Rollback
To revert a faulty release immediately without waiting for CI rebuilds, run `kubectl argo rollouts undo api-gateway -n prod`. Rollbacks restore the prior container digest and Envoy routing weights within 45 seconds. Feature flags should be toggled off in LaunchDarkly prior to pod rollback if the regression is isolated to a gated code path.
