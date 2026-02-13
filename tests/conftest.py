"""
Root conftest.py for pytest.

Ensures project root is on sys.path so that both
'src' and 'experiments' packages can be imported in tests.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
