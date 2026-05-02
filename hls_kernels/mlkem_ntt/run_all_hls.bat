@echo off
REM Auto-generated runner for v++ --mode hls (Vitis 2024.2+).
REM Adjust V_PP if your install path differs.
set V_PP="F:\AMDDesignTools\2025.2\Vitis\bin\v++.bat"

cd /d %~dp0

echo === Synthesizing kyber_ntt_naive ===
%V_PP% -c --mode hls --config kyber_ntt_naive.cfg --work_dir kyber_ntt_naive_proj
if errorlevel 1 goto :err

echo === Synthesizing kyber_ntt_full ===
%V_PP% -c --mode hls --config kyber_ntt_full.cfg --work_dir kyber_ntt_full_proj
if errorlevel 1 goto :err

echo === Done. Reports under *_proj\hls\syn\report\ ===
exit /b 0

:err
echo Synthesis failed.
exit /b 1
