@echo off
setlocal
pushd "%~dp0" || exit /b 1
uv run --project .. --python ">=3.11" gputty kaggle %*
set "rc=%errorlevel%"
popd
exit /b %rc%
