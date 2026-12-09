@echo off
setlocal
set ROOT=%~dp0..
cmake -S "%ROOT%" -B "%ROOT%\build-win" -G "Visual Studio 17 2022" -A x64 -DTVB_GUI_BUILD_TESTS=ON
cmake --build "%ROOT%\build-win" --config Release -j
ctest --test-dir "%ROOT%\build-win" -C Release --output-on-failure
if exist "%ROOT%\build-win\Release\tvb-studio.exe" (
  echo Built standalone Windows GUI binary: %ROOT%\build-win\Release\tvb-studio.exe
)
if exist "%ROOT%\build-win\Release\tvb-tui.exe" (
  echo Built standalone Windows TUI binary: %ROOT%\build-win\Release\tvb-tui.exe
)
