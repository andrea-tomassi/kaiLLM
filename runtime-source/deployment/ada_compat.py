# SPDX-License-Identifier: Apache-2.0
"""Present an Ada GPU (compute capability 8.9) as Ampere (8.6) to the runtime.

kaiLLM qualifies and dispatches on four exact compute capabilities: 7.5, 8.6, 12.0 and 12.1. The RTX 40 series is
8.9 and is refused at the launcher, although its kernels are binary compatible with it: a cubin runs on any GPU of the
same major revision with an equal or higher minor revision (NVIDIA, Ada GPU Architecture Compatibility Guide), and
the sm86 payload ships cubins only, no PTX, so there is nothing for the driver to JIT and the 8.9 card is kept out
by these checks alone.

The plugin reads the capability through torch.cuda.get_device_capability in about 120 places. Instead of editing
each, this module reports (8, 6) from that one reader once it has verified the device really is (8, 9). Every kernel
selector then picks the sm86 binaries it was qualified with, and the launcher, the catalog and the extension build
agree.

Opt-in: the launcher sets KAILLM_ADA_AS_AMPERE=1 in the child environment only when the card reports 8.9. On any
other GPU this module changes nothing. vLLM's own platform reader (vllm.platforms.current_platform) derives from
torch and is left alone.
"""

import os

ADA = (8, 9)
AMPERE = (8, 6)
_active = False


def apply():
    """Make torch.cuda.get_device_capability report (8, 6) on an (8, 9) device. Idempotent; True when active."""
    global _active
    if _active or os.environ.get("KAILLM_ADA_AS_AMPERE") != "1":
        return _active
    try:
        import torch
    except ImportError:
        return False
    original = torch.cuda.get_device_capability

    def get_device_capability(device=None):
        capability = tuple(original(device))
        return AMPERE if capability == ADA else capability

    torch.cuda.get_device_capability = get_device_capability
    _active = True
    return True
