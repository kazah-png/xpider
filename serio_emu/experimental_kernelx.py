"""Small, opt-in Xbox ERA service experiments; not a console implementation.

GetConsoleType follows the behavior in the MIT-licensed SlimEra reference:
https://github.com/XWine1/SlimEra/blob/397807a9563f62b56cf7aaea9809b6fa635ba651/kernelx.cpp
https://github.com/XWine1/SlimEra/blob/397807a9563f62b56cf7aaea9809b6fa635ba651/era.h
Copyright (c) 2025 XWine1. See third_party/SlimEra.LICENSE for the MIT license.
"""


CONSOLE_TYPE_XBOX_ONE = 1


def _get_console_type(_rcx: int, _rdx: int, _r8: int, _r9: int) -> int:
    """Return SlimEra's experimental Xbox One console type constant."""
    return CONSOLE_TYPE_XBOX_ONE


def kernelx_services() -> dict[tuple[str, str], object]:
    """Create an opt-in service registry for the one supported ERA import.

    This is not automatically registered by the PE runner or command line. It
    does not provide the remaining kernelx APIs or establish compatibility.
    """
    return {("kernelx.dll", "GetConsoleType"): _get_console_type}
