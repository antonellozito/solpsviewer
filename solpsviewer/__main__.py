"""Start of solpsviewer, run as python <this folder> OPTIONS (bin/solpsviewer
does that): this folder loaded as the package solpsviewer, which loads the
Python tools of the SOLPS-ITER installation ($SOLPSTOP/lib/python), then the
command line (launch.main).

Any Python 3 syntax, so that an old interpreter still prints the messages.
"""

import os
import sys

if not __package__:
    # run as a directory or file: load this directory as the package
    # solpsviewer, and not its modules as top-level modules
    import importlib.util
    _here = os.path.dirname(os.path.realpath(__file__))
    sys.path = [p for p in sys.path
                if os.path.realpath(p or ".") != _here]
    _spec = importlib.util.spec_from_file_location(
        "solpsviewer", os.path.join(_here, "__init__.py"),
        submodule_search_locations=[_here])
    sys.modules["solpsviewer"] = importlib.util.module_from_spec(_spec)
    try:
        _spec.loader.exec_module(sys.modules["solpsviewer"])
    except ImportError as _err:
        _solps = sys.modules.get("solpsviewer.solps")
        if _solps is None or not isinstance(_err, _solps.Missing):
            raise
        sys.stderr.write("solpsviewer: %s\n" % _err)
        sys.exit(2)

from solpsviewer import launch  # noqa: E402

if __name__ == "__main__":
    sys.exit(launch.main())
