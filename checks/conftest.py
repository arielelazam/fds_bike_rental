"""Make the repo-root modules (data, features, models, metrics) importable from checks/."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# On some Windows machines joblib cannot count physical cores and emits a UserWarning the first time
# scikit-learn asks (e.g. PoissonRegressor.fit). It is environment noise, but `-W error::UserWarning`
# turns it into a failure. loky honours LOKY_MAX_CPU_COUNT only when it is below the logical core
# count, hence one less. Thread counts do not enter any check's expected values.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) - 1)))
