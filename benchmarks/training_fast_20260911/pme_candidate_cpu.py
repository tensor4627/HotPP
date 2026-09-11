"""Run the independent original-PME oracle tests for the metric candidate."""
import pytest
from pme_metric_candidate import activate

activate()
raise SystemExit(pytest.main(['unittests/test_training_acceleration.py', '-k', 'pme and not cuda', '-q',
    '--junitxml=benchmarks/training_fast_20260911/cpu_pme_metric_complete.xml']))
