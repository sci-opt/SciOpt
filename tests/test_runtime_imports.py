"""Import checks for the reduced paper runtime."""


def test_import_runtime_surface():
    import sciopt  # noqa: F401
    import sciopt.cli  # noqa: F401
    from sciopt.data.module import BaseDataModule  # noqa: F401
    from sciopt.surrogate_models import (  # noqa: F401
        CachedScoreSurrogate,
        DeterministicHead,
        Ensemble,
        GP,
        RFSurrogate,
        VBLL,
    )
