"""Entry point for the native, server-free offline desktop edition."""
import sys
from offline_desktop.runtime import NetworkGuard,configure_paths


def main():
    guard=NetworkGuard().install(); configure_paths()
    if '--self-test' in sys.argv:
        from offline_desktop.self_test import run
        target=sys.argv[sys.argv.index('--self-test')+1]
        video=sys.argv[sys.argv.index('--smoke-video')+1] if '--smoke-video' in sys.argv else None
        fixture=sys.argv[sys.argv.index('--selection-fixture')+1] if '--selection-fixture' in sys.argv else None
        return run(target,guard,video,fixture)
    from PySide6.QtWidgets import QApplication
    from offline_desktop.gui import Window
    app=QApplication(sys.argv); app.setApplicationName('VolleyTactix Offline'); app.setOrganizationName('VolleyTactix')
    window=Window();window.show()
    return app.exec()


if __name__=='__main__': sys.exit(main())
