# Billing, Invoices, and SLA Credits

## Uptime Service Level Agreement
Enterprise contracts guarantee 99.95% monthly uptime measured across external synthetic probes in US-East, EU-West, and AP-Southeast. Scheduled maintenance announced at least 72 hours in advance is excluded from downtime calculations. Monthly uptime between 99.0% and 99.95% qualifies for a 10% service credit; uptime below 99.0% qualifies for a 25% service credit.

## Credit Claim Window and Billing Cycles
Invoices are generated on the 1st of each calendar month in UTC and charged net-30 for Enterprise accounts or immediately via Stripe for Starter and Growth plans. To claim an SLA credit, customers must submit a support ticket referencing affected timestamps within 15 business days of the end of the billing month. Approved credits apply to the next invoice and are not redeemable as cash refunds.

## Overages and Grace Buffers
Workspaces exceeding their monthly event quota enter a 48-hour soft grace buffer before ingestion throttling begins. Overage usage beyond the included tier allowance is billed at $0.12 per 10,000 events for Growth plans and $0.08 per 10,000 events for Enterprise plans.
