"""Value-of-adaptivity study for epidemic screening."""

# NumPy release that generated the registered scenario banks and the Stage 1 results.
# Other releases draw some binomial variates differently (NumPy 2.1.3, which Databricks
# Runtime 18 LTS ships, diverges from 2.5.1 now and then), so exact reproduction needs
# this version.
NUMPY_VERSION = "2.5.1"
