"""Settings for every test: nothing here may reach the internet by accident."""

import os

# Asking OpenRouter who serves a model is on by default; tests that want it pass their
# own stand-in listing.
os.environ["BELT_ROUTE_CHECK"] = "off"
