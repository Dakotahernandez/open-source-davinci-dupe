# How PyInstaller packs Splicewell. Run from the repo's root:
#     python -m PyInstaller packaging/splicewell.spec --noconfirm
# It makes dist/Splicewell (a folder), and on a Mac dist/Splicewell.app as well.
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packaging")]

import collect_licenses  # noqa: E402
import make_icons  # noqa: E402

import splicewell  # noqa: E402

BUILD = ROOT / "build"
collect_licenses.collect(BUILD / "licenses")
make_icons.main(BUILD / "icons")
WIN, MAC = sys.platform == "win32", sys.platform == "darwin"
numbers = tuple(int(n) for n in re.findall(r"\d+", splicewell.__version__)[:3])

version = None
if WIN:
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    four = (*numbers, 0)
    text = {
        "ProductName": "Splicewell", "FileDescription": "Splicewell video editor", "InternalName": "Splicewell",
        "OriginalFilename": "Splicewell.exe", "ProductVersion": splicewell.__version__, "FileVersion": splicewell.__version__,
    }
    version = VSVersionInfo(
        ffi=FixedFileInfo(filevers=four, prodvers=four),
        kids=[StringFileInfo([StringTable("040904B0", [StringStruct(k, v) for k, v in text.items()])]),
              VarFileInfo([VarStruct("Translation", [0x0409, 1200])])],
    )

# Effects and panels are imported by name, so nothing in the code shows PyInstaller that they are needed.
hidden = collect_submodules("splicewell") + collect_submodules("wgpu.backends.wgpu_native")
libraries = ["*.dll", "*.so", "*.dylib"]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    binaries=collect_dynamic_libs("wgpu", search_patterns=libraries),
    datas=[
        *collect_data_files("splicewell"),
        *collect_data_files("wgpu", includes=["resources/*.h", "resources/*.idl"]),
        (str(BUILD / "licenses"), "licenses"),
        (str(ROOT / "docs" / "THIRD_PARTY.md"), "docs"),  # the About box shows it
    ],
    hiddenimports=hidden,
    excludes=[
        "tkinter", "pytest", "_pytest", "PIL", "matplotlib", "IPython", "setuptools", "pip", "pydoc_data",
        "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQuickControls2", "PySide6.QtSql",
        "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtUiTools", "PySide6.QtXml",
    ],
)

# Parts of Qt that come along with its plugins but that a program made of plain widgets never loads.
UNUSED = re.compile(
    r"(Qt6?(Qml|Quick|VirtualKeyboard|Pdf|Sql|Test|Designer|Help|ShaderTools|LabsStyleKit)\w*[.\-_]"
    r"|Qt(Qml|Quick|VirtualKeyboard|Pdf)\w*\.framework"
    r"|opengl32sw\.dll|/(qmltooling|sqldrivers|designer|vectorimageformats)/|virtualkeyboard|qpdf"
    r"|PySide6/(Qt/)?translations/|PySide6/(Qt/)?qml/|(egldeviceintegrations|qeglfs)"
    r"|platformthemes/libqgtk3|^lib(gtk-3|gdk|atk|atspi|pango|cairo|epoxy|thai|datrie))", re.I)
a.binaries = [x for x in a.binaries if not UNUSED.search(x[0].replace("\\", "/"))]
a.datas = [x for x in a.datas if not UNUSED.search(x[0].replace("\\", "/"))]

exe = EXE(  # noqa: F821
    PYZ(a.pure), a.scripts, exclude_binaries=True, name="Splicewell", console=not (WIN or MAC), upx=False,  # noqa: F821
    icon=str(BUILD / "icons" / ("splicewell.icns" if MAC else "splicewell.ico")) if WIN or MAC else None, version=version,
)
folder = COLLECT(exe, a.binaries, a.datas, upx=False, name="Splicewell")  # noqa: F821

if MAC:
    app = BUNDLE(  # noqa: F821
        folder, name="Splicewell.app", icon=str(BUILD / "icons" / "splicewell.icns"),
        bundle_identifier="io.github.dakotahernandez.splicewell", version=splicewell.__version__,
        info_plist={
            "CFBundleDisplayName": "Splicewell",
            "CFBundleVersion": splicewell.__version__,
            "LSApplicationCategoryType": "public.app-category.video",
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "NSSupportsAutomaticGraphicsSwitching": False,
            "NSMicrophoneUsageDescription": "Splicewell records your voice when you press record on a sound track.",
            "NSPrincipalClass": "NSApplication",
            "CFBundleDocumentTypes": [{
                "CFBundleTypeName": "Splicewell project",
                "CFBundleTypeRole": "Editor",
                "CFBundleTypeIconFile": "splicewell.icns",
                "LSHandlerRank": "Owner",
                "LSItemContentTypes": ["io.github.dakotahernandez.splicewell.project"],
            }],
            "UTExportedTypeDeclarations": [{
                "UTTypeIdentifier": "io.github.dakotahernandez.splicewell.project",
                "UTTypeDescription": "Splicewell project",
                "UTTypeConformsTo": ["public.data"],
                "UTTypeTagSpecification": {"public.filename-extension": [splicewell.PROJECT_SUFFIX.lstrip(".")]},
            }],
        },
    )
