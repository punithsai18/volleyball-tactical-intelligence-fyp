; Compile only through build_offline.py, which checks the requested edition.
#ifndef AppSource
  #define AppSource "..\dist\VolleyTactixOfflineCore"
#endif
[Setup]
AppId={{1AF1F9CB-D98F-4719-90BE-765C4927FF37}
AppName=VolleyTactix Offline Core Preview
AppVersion=0.1.0
DefaultDirName={localappdata}\Programs\VolleyTactixOffline
DefaultGroupName=VolleyTactix Offline
PrivilegesRequired=lowest
OutputDir=..\dist\installer
OutputBaseFilename=VolleyTactixOfflineCorePreviewSetup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
[Files]
Source: "{#AppSource}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\VolleyTactix Offline"; Filename: "{app}\VolleyTactixOfflineCore.exe"
Name: "{autodesktop}\VolleyTactix Offline"; Filename: "{app}\VolleyTactixOfflineCore.exe"
[Run]
Filename: "{app}\VolleyTactixOfflineCore.exe"; Description: "Launch offline player analyzer"; Flags: nowait postinstall skipifsilent
; User data in LocalAppData/VolleyTactixOffline intentionally survives uninstall.
