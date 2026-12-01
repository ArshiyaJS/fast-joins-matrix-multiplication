import os
import sys
import platform
import subprocess
from typing import Dict, Any


# ==========================================================================
# Machine and Build Description (recorded with every result)
# ==========================================================================
def _run(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ''


def machine_info() -> Dict[str, Any]:
    """CPU, cores, caches, RAM, power plan, compiler and library versions."""
    import numpy as np
    import pandas as pd
    info: Dict[str, Any] = {
        'hostname': platform.node(),
        'os': platform.platform(),
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'logical_cores': os.cpu_count(),
    }
    try:
        import duckdb
        info['duckdb'] = duckdb.__version__
    except ImportError:
        pass

    if sys.platform.startswith('win'):
        ps = ("$p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
              "$m = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; "
              "\"$($p.Name)|$($p.NumberOfCores)|$($p.L2CacheSize)|$($p.L3CacheSize)|$m\"")
        parts = _run(['powershell', '-NoProfile', '-Command', ps]).split('|')
        if len(parts) == 5:
            info['cpu'] = parts[0].strip()
            info['physical_cores'] = int(parts[1] or 0)
            info['l2_cache_kb'] = int(parts[2] or 0)
            info['l3_cache_kb'] = int(parts[3] or 0)
            info['ram_gb'] = round(int(parts[4] or 0) / 2 ** 30, 1)
        scheme = _run(['powercfg', '/getactivescheme'])
        info['power_plan'] = scheme.split('(')[-1].rstrip(')') if '(' in scheme else scheme
    else:
        cpu = _run(['sh', '-c', "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"])
        info['cpu'] = cpu.strip()
        info['l2_cache'] = _run(['getconf', 'LEVEL2_CACHE_SIZE'])
        info['l3_cache'] = _run(['getconf', 'LEVEL3_CACHE_SIZE'])
        info['governor'] = _run(['sh', '-c', 'cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null'])

    try:
        from fastjoins import build_info
        info['build'] = build_info()
    except ImportError:
        pass
    info['git_hash'] = _run(['git', 'rev-parse', 'HEAD'])
    info['omp_num_threads'] = os.environ.get('OMP_NUM_THREADS', '')
    return info
