param(
    [string]$PythonExe = "python",
    [string]$ResultRoot = "results/reproduction"
)
$ErrorActionPreference = "Stop"
function Run-Python {
    & $PythonExe @args
    if ($LASTEXITCODE -ne 0) { throw "Python command failed with exit code $LASTEXITCODE" }
}
Run-Python -m unittest discover -s tests -v
Run-Python cache_rl.py run --config configs/pilot.json --out "$ResultRoot/pilot"
Run-Python plot_results.py --out "$ResultRoot/pilot"
Run-Python cache_rl.py run --config configs/main.json --out "$ResultRoot/main"
Run-Python validate_results.py --out "$ResultRoot/main"
Run-Python plot_results.py --out "$ResultRoot/main"
Run-Python cache_rl.py run --config configs/sensitivity.json --out "$ResultRoot/sensitivity"
Run-Python validate_results.py --out "$ResultRoot/sensitivity"
Run-Python plot_results.py --out "$ResultRoot/sensitivity"
Run-Python followup.py run --out "$ResultRoot/followup" --main "$ResultRoot/main" --sensitivity "$ResultRoot/sensitivity"
Run-Python followup.py validate --out "$ResultRoot/followup"
Run-Python plot_followup.py --out "$ResultRoot/followup"
Run-Python phase_shift.py run --out "$ResultRoot/phase_shift"
Run-Python phase_shift.py validate --out "$ResultRoot/phase_shift"
Run-Python plot_phase_shift.py --out "$ResultRoot/phase_shift"
Run-Python rl_variants.py run --out "$ResultRoot/rl_variants"
Run-Python structure_checks.py run --out "$ResultRoot/structure_checks"
