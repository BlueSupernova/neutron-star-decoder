"""Explicit numerical diagnostic EOS wrapper; never physical admission."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DiagnosticEOS:
    """Opt into acausal numerical diagnostics and retain the reason on outputs.

    This is an explicit trust decision by the caller, not validation of the EOS.
    Domain, finite-state and surface/interface checks still apply.
    """
    eos: object
    reason: str

    def __post_init__(self):
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("diagnostic reason must be nonempty")

    def __getattr__(self, name):
        # copy and pickle look up special methods before ``eos`` is set; delegating those would recurse forever.
        if name == "eos" or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(name)
        return getattr(self.eos, name)


def diagnostic_reason(eos):
    from nseos import Incompressible
    if type(eos) is DiagnosticEOS:
        return eos.reason
    if type(eos) is Incompressible:
        return "analytic uniform-density benchmark; infinite sound speed"
    return None

# Curated distribution API; generated without modifying kernels.
__all__ = ['DiagnosticEOS']
__api_stability__ = {'DiagnosticEOS': 'experimental'}
