"""Unit tests retain fixtures across app lifespans; demo lifecycle is tested explicitly."""
import os

os.environ["DEMO_RESET_ON_STARTUP"] = "false"

os.environ["PI_RUNNER_URL"] = ""
os.environ["PI_RUNNER_TOKEN"] = ""

# Never read or modify the developer's saved workspace configuration.
import tempfile
_test_config = tempfile.TemporaryDirectory(prefix="rag-test-settings-")
os.environ["RAG_SETTINGS_FILE"] = os.path.join(_test_config.name, "settings.json")

os.environ["DURABLE_DOCUMENT_JOBS"] = "false"
