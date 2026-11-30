"""Unit tests retain fixtures across app lifespans; demo lifecycle is tested explicitly."""
import os

os.environ["DEMO_RESET_ON_STARTUP"] = "false"

os.environ["PI_RUNNER_URL"] = ""
os.environ["PI_RUNNER_TOKEN"] = ""
