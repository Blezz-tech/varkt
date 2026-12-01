"""Совместимый реэкспорт констант.

Значения живут в `mission/config.py`; файл оставлен для старых запусков
(`python3 -c "import constants"` из каталога `src`).
"""

from mission.config import *  # noqa: F401,F403
from mission.config import OUT, ROOT  # noqa: F401,E402
