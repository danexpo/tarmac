@echo off
rem ---------------------------------------------------------------------------
rem  Tarmac GPU lease wrapper for Steam games on a Windows gaming PC.
rem
rem  Steam: right-click the game > Properties > General > Launch Options:
rem      "C:\tarmac\steam-lease.bat" %command%
rem
rem  On launch, Tarmac evicts idle LLM engines from this PC's GPUs and leases
rem  them to the game; when the game exits the lease is released and models
rem  can load again. If the coordinator is unreachable, the game starts anyway
rem  without a lease (fail-open), so the PC stays usable when the fleet is down.
rem
rem  Settings: edit the defaults below, or set them as user environment
rem  variables (System Properties > Environment Variables).
rem  The lease API needs an admin-scope key: copy the coordinator's
rem  secrets\admin.key to TARMAC_KEY_FILE and keep that file private.
rem
rem  Games whose launcher starts the real game and exits right away release
rem  the lease early; point Steam at the game executable when possible.
rem ---------------------------------------------------------------------------
setlocal

if not defined TARMAC_EXE      set "TARMAC_EXE=C:\tarmac\tarmac-windows-amd64.exe"
if not defined TARMAC_NODE     set "TARMAC_NODE=gaming-pc"
if not defined TARMAC_URL      set "TARMAC_URL=http://10.0.0.1:8092"
if not defined TARMAC_KEY_FILE set "TARMAC_KEY_FILE=C:\tarmac\tarmac-config\secrets\admin.key"

if "%~1"=="" goto usage

rem No if-blocks around expanded paths: a ")" in a path would end the block.
set "TARMAC_SKIP="
if not exist "%TARMAC_EXE%" set "TARMAC_SKIP=%TARMAC_EXE% not found"
if not defined TARMAC_SKIP if not exist "%TARMAC_KEY_FILE%" set "TARMAC_SKIP=key file %TARMAC_KEY_FILE% not found"

rem Quick reachability check (curl.exe ships with Windows 10 1803+).
set "TARMAC_CURL="
where curl.exe >nul 2>&1 && set "TARMAC_CURL=1"
if not defined TARMAC_SKIP if defined TARMAC_CURL curl.exe -fsS -m 3 -o nul "%TARMAC_URL%/health" >nul 2>&1 || set "TARMAC_SKIP=coordinator %TARMAC_URL% unreachable"
if defined TARMAC_SKIP goto nolease

title Tarmac lease: %TARMAC_NODE% (steam)
"%TARMAC_EXE%" lease --node %TARMAC_NODE% --all-gpus --for steam --owner "%USERNAME%" -- %*
exit /b %ERRORLEVEL%

:usage
echo usage: "%~f0" %%command%%
echo Set this as the game's Steam launch option.
exit /b 2

:nolease
echo tarmac: %TARMAC_SKIP%, launching without a GPU lease
%*
exit /b %ERRORLEVEL%
