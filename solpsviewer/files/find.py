"""Files of a run found as B2.5 finds them (find_file): the folder, the
one above it, ../baserun and ../../baserun."""

import os

SEARCH = ("", "../", "../baserun/", "../../baserun/")


def find_file(folder, name):
    """The name as B2.5 opens it (relative to folder: name,
    ../name, ...) of the first that exists, or None."""
    for prefix in SEARCH:
        if os.path.exists(os.path.join(folder, prefix + name)):
            return prefix + name
    return None


def path(folder, name):
    """Absolute path of find_file(folder, name), or None."""
    rel = find_file(folder, name)
    return None if rel is None else os.path.normpath(
        os.path.join(folder, rel))
