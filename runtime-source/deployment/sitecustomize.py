"""Keep deployment imports independent of temporary experiment bootstraps.

When the launcher has recognised an Ada card (KAILLM_ADA_AS_AMPERE=1, set only for compute capability 8.9), torch
reports it as Ampere so the runtime takes its qualified sm86 path. Every interpreter in the child process tree
imports this file at start-up, before torch is used. On any other GPU it does nothing.
"""

import os

if os.environ.get("KAILLM_ADA_AS_AMPERE") == "1":
    try:
        import ada_compat

        ada_compat.apply()
    except Exception:
        # Never break the interpreter start-up: without the patch the runtime simply refuses 8.9 as before.
        pass
