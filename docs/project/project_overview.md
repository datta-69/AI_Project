# PromptShield AI project overview

PromptShield AI is a local defensive screening aid for evaluating user
submitted text before another system consumes it. It demonstrates dataset
auditing, leakage-aware model comparison, local Flask inference, feature
explanations, opt-in history retention, and transparent limitations.

The application is not a security boundary or an automated enforcement
system. It predicts safe versus malicious using a binary public dataset and
cannot identify a malicious example as specifically an injection or jailbreak.
Do not expose the current local-only app as a shared public service without
authentication, authorization, rate limiting, and a reviewed deployment
configuration.

Start with the root `README.md` for setup, the API documentation, and the
system architecture.
