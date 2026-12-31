"""End-nozzle blockage and RCCA spider proximity closures (Ring 0B)."""

from pysubchannel.closures.nozzles.exponential_spider import spider_proximity_factor
from pysubchannel.closures.nozzles.idelchik_blockage import blockage_loss_coefficient

__all__ = ["blockage_loss_coefficient", "spider_proximity_factor"]
