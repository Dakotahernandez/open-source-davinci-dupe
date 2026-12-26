from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)

    if "--self-test" in argv[1:]:
        import logging
        import tempfile

        os.environ["SPLICEWELL_HOME"] = tempfile.mkdtemp(prefix="splicewell-test-")  # never the person's own
        from .selftest import run

        logging.basicConfig(level=logging.INFO)
        return run(next(iter(argv[argv.index("--self-test") + 1 :]), ""))

    if argv[1:2] and argv[1] in ("render", "presets", "encoders"):
        from .cli import main as cli

        return cli(argv[1:])

    from .config import Settings
    from .ui import crash

    crash.start_log()
    settings = Settings()
    if settings["appearance.ui_scale"] != 100:  # Qt reads this once, before the app exists
        os.environ.setdefault("QT_SCALE_FACTOR", str(settings["appearance.ui_scale"] / 100))

    from .ui.app import SplicewellApp

    return SplicewellApp(argv).run()


if __name__ == "__main__":
    sys.exit(main())
