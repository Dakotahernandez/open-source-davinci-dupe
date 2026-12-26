; The Windows installer, made with Inno Setup 6:
;   ISCC.exe /DAppVersion=0.1.0 packaging\windows\splicewell.iss
; It installs for the person who runs it, so it needs no administrator.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{8E0C7B52-6B1C-4B57-9C5B-6C1B0F0C7A41}
AppName=Splicewell
AppVersion={#AppVersion}
AppPublisher=The Splicewell project
AppPublisherURL=https://github.com/Dakotahernandez/open-source-davinci-dupe
SourceDir=..\..
OutputDir=dist
OutputBaseFilename=Splicewell-{#AppVersion}-windows-x64-setup
SetupIconFile=build\icons\splicewell.ico
UninstallDisplayIcon={app}\Splicewell.exe
DefaultDirName={autopf}\Splicewell
DefaultGroupName=Splicewell
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
ChangesAssociations=yes
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "Put a shortcut on the desktop"; Flags: unchecked
Name: openprojects; Description: "Open .splicewell project files with Splicewell"

[InstallDelete]
; An update must not leave the last version's libraries behind.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "dist\Splicewell\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Splicewell"; Filename: "{app}\Splicewell.exe"
Name: "{autodesktop}\Splicewell"; Filename: "{app}\Splicewell.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.splicewell"; ValueType: string; ValueName: ""; ValueData: "Splicewell.Project"; Flags: uninsdeletevalue; Tasks: openprojects
Root: HKA; Subkey: "Software\Classes\Splicewell.Project"; ValueType: string; ValueName: ""; ValueData: "Splicewell project"; Flags: uninsdeletekey; Tasks: openprojects
Root: HKA; Subkey: "Software\Classes\Splicewell.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\Splicewell.exe,0"; Tasks: openprojects
Root: HKA; Subkey: "Software\Classes\Splicewell.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\Splicewell.exe"" ""%1"""; Tasks: openprojects

[Run]
Filename: "{app}\Splicewell.exe"; Description: "Start Splicewell"; Flags: nowait postinstall skipifsilent
