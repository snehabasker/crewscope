"""crewscope: a CrewAI crew you can see inside."""

import os

# CrewAI sends anonymous usage telemetry by default. A bank-style project should not.
# These only switch off CrewAI's own reporting; our tracer uses a private provider.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
