# Authentication and Single Sign-On (SSO)

## Token Lifetimes and Refresh Flow
Access tokens issued by the identity gateway are signed RS256 JWTs with a 15-minute time-to-live (TTL). Refresh tokens are opaque, single-use credentials valid for 14 days on standard web sessions and 24 hours on high-privilege admin sessions. Every refresh call rotates the refresh token and invalidates the previous token family if reuse is detected.

## Enterprise SAML 2.0 and OIDC SSO
Enterprise workspaces can enforce SAML 2.0 or OpenID Connect (OIDC) single sign-on via the Admin Console. When SSO enforcement is active, password logins are disabled for all non-owner accounts; workspace owners retain a hardware MFA break-glass login path. SAML assertions must include `email`, `external_id`, and `groups` attributes, and clock skew tolerance is capped at 120 seconds.

## Service Account API Keys
Automated pipelines authenticate with scoped API keys prefixed by `sk_live_` or `sk_test_`. Keys inherit role-based permissions (`read`, `write`, `admin`) and support IP allowlists in CIDR format. Rotating an API key allows a configurable 48-hour dual-key overlap window before the old secret is revoked.
