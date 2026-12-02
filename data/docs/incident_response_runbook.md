# Incident Response Runbook

## Severity Classification
Severity 1 (SEV-1) incidents represent total service unavailability or confirmed data loss affecting production tenants, requiring an initial acknowledgment within 10 minutes and status updates every 30 minutes. Severity 2 (SEV-2) incidents involve degraded performance or partial regional failure with a 30-minute acknowledgment target. Severity 3 (SEV-3) covers minor non-blocking defects addressed during standard business hours.

## Pager Escalation and Roles
The on-call primary engineer acts as Incident Commander (IC) until relieved. For any SEV-1 incident, the IC pages the database reliability lead and security on-call within 15 minutes and opens a dedicated incident bridge channel (`#inc-YYYYMMDD-slug`). Communication updates to customers are posted exclusively by the Communications Lead after IC sign-off.

## Post-Incident Review
Blameless postmortems are mandatory for all SEV-1 and SEV-2 incidents and must be drafted within 48 hours of resolution. Every postmortem records root cause, timeline in UTC, detection gap, and tracked corrective action items with assigned owners and due dates.
