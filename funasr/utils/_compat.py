#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
# MIT License (https://opensource.org/licenses/MIT)

"""
Compatibility module for Python 3.12+

distutils.version was removed in Python 3.12.
This module provides a drop-in replacement using packaging.version.
"""

import sys

try:
    from packaging.version import Version, parse
except ImportError:
    raise ImportError(
        "The 'packaging' package is required. "
        "Please install it with: pip install packaging"
    )


class LooseVersion:
    """
    Drop-in replacement for distutils.version.LooseVersion.
    
    Uses packaging.version.parse internally for compatibility.
    """
    
    def __init__(self, vstring: str):
        self.vstring = vstring
        self._version = parse(vstring)
    
    def __str__(self) -> str:
        return self.vstring
    
    def __repr__(self) -> str:
        return f"LooseVersion('{self.vstring}')"
    
    def _cmp(self, other) -> int:
        if isinstance(other, str):
            other = LooseVersion(other)
        if not isinstance(other, LooseVersion):
            return NotImplemented
        
        if self._version < other._version:
            return -1
        elif self._version == other._version:
            return 0
        else:
            return 1
    
    def __eq__(self, other) -> bool:
        return self._cmp(other) == 0
    
    def __lt__(self, other) -> bool:
        return self._cmp(other) < 0
    
    def __le__(self, other) -> bool:
        return self._cmp(other) <= 0
    
    def __gt__(self, other) -> bool:
        return self._cmp(other) > 0
    
    def __ge__(self, other) -> bool:
        return self._cmp(other) >= 0
    
    def __ne__(self, other) -> bool:
        return self._cmp(other) != 0


def apply_distutils_compat_patch():
    """
    Apply monkey patch to provide distutils.version.LooseVersion.
    
    This should be called before any modules that use distutils.version
    are imported.
    """
    import types
    
    distutils = types.ModuleType('distutils')
    distutils_version = types.ModuleType('distutils.version')
    distutils_version.LooseVersion = LooseVersion
    distutils.version = distutils_version
    
    sys.modules['distutils'] = distutils
    sys.modules['distutils.version'] = distutils_version
    
    return True
