"""
Make DSSATTools importable on Windows without symlink privilege.

DSSATTools sets up %TEMP%/DSSAT048 with os.symlink (fails: WinError 1314) and
re-imports choke on leftover read-only copies. Call prepare() BEFORE
`import DSSATTools`.
"""
import os, shutil, stat, tempfile


def _rm_ro(func, path, exc):
    try:
        os.chmod(path, stat.S_IWRITE)
    except Exception:
        pass
    try:
        func(path)
    except Exception:
        pass


def prepare(short_root="C:\\dt", unique=False):
    # DSSAT's Fortran path buffers are short: keep the temp root tiny so that
    # <root>/DSSAT048/Genotype/WHCER048.CUL is not truncated. MUST run before
    # the first `import DSSATTools` (DSSAT_HOME is computed at import time).
    root = short_root
    if unique:
        os.makedirs(short_root, exist_ok=True)
        root = tempfile.mkdtemp(prefix="d", dir=short_root)
    os.makedirs(root, exist_ok=True)
    os.environ["TEMP"] = root
    os.environ["TMP"] = root
    tempfile.tempdir = root
    home = os.path.join(root, "DSSAT048")
    if os.path.exists(home):
        shutil.rmtree(home, onerror=_rm_ro)
    _real = os.symlink

    def _sym(src, dst, target_is_directory=False, **kw):
        try:
            _real(src, dst)
        except OSError:
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
    os.symlink = _sym
