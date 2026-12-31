"""阶段 A：时序 head/wrist 残差适配器。"""

from . import config
from .model import TemporalResidualAdapter

__all__ = ["config", "TemporalResidualAdapter"]
